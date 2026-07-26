#!/usr/bin/env bash
# 8-GPU normal-pod UNIFIED training for mm_codex (no external vLLM).
#
# Layout (single H200 node × 8 GPU):
#   GPU 0-7 : verl actor + verl-internal vLLM rollout (tp=2, 4 replicas,
#             hybrid engine). No external vLLM, no standalone gateway.
#             codex CLI → trainer-managed gateway (port 9090 by default,
#               cumulative_token_mode + renderer_family=qwen3.5 via hydra)
#             → verl-internal vLLM (Dynamic Worker Registration).
#
# Validated by cookbooks/multimodal_codex/train_debug_1gpu_unified.sh:
#   - Gateway auto-registers verl workers ✅
#   - codex → gateway → verl-vLLM rollout returns reward > 0 ✅
#   - Multimodal image input works ✅
#   (1-GPU failed only at policy update OOM — 8-GPU FSDP shard resolves it.)
#
# Stable hparams inherited from baseline B (mm-24h-b, step 70+, lr=5e-6):
#   LR=5e-6 (2e-5 mode collapses); MAX_PROMPT_LEN=16384 (workaround verl NT
#   ragged_idx bug); MAX_RESPONSE_LEN=4096; ROLLOUT_N=5; use_dynamic_bsz=False.
#
# Logs: /local-ssd/mm-24h-8gpu-unified/train.log (also via --s3-log to S3)
# Checkpoints: /local-ssd/mm-24h-8gpu-unified/exp/  → S3 sync every 60s in background
set -euo pipefail

: "${ROLLOUT_N:=5}"
: "${MAX_PROMPT_LEN:=16384}"      # workaround verl NT ragged_idx bug
: "${MAX_RESPONSE_LEN:=4096}"
: "${MAX_MODEL_LEN:=32768}"
: "${GPU_MEM_UTIL:=0.6}"
: "${LR:=5e-6}"                   # baseline B validated; 2e-5 mode collapses
: "${TOTAL_EPOCHS:=20}"
: "${SAVE_FREQ:=15}"
: "${MM_CODEX_TRAIN_SIZE:=256}"
: "${WANDB_PROJECT:=mmcodex-24h}"
: "${EXPERIMENT_NAME:=mm-24h-8gpu-unified}"
export MM_CODEX_TRAIN_SIZE
: "${PROJECT_DIR:=/data/work/rllm}"
: "${MODEL:=Qwen/Qwen3.5-9B}"
: "${LOG_ROOT:=/local-ssd/mm-24h-8gpu-unified}"
: "${CKPT_S3:=s3://arcwm-code-us-west-2/ericzyma/experiments/mm-24h-8gpu-unified}"

mkdir -p "$LOG_ROOT"
cd "$PROJECT_DIR"

# --------- 0. Import AWS creds if SSH shell (no-op if PID 1 already has them) ---------
if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(AWS_|KOALA_|S3_)' | sed 's/^/export /')"
fi

# --------- 1. venv restore (skip if already present) ---------
if [[ ! -x /tmp/uv-venv/bin/python ]]; then
    echo "[full] restoring rllm-venv-cu128 from S3"
    rm -rf /tmp/uv-venv
    s5cmd cat s3://arcwm-code-us-west-2/ericzyma/tools/rllm-venv-cu128.tar | tar xf - -C /tmp/
fi

# --------- 1a. install observability plugins (idempotent — uv detects same version) ---------
_UV_PIP=/tmp/uv-venv/bin/uv
_VENV_BIN=/tmp/uv-venv/bin/python
if [[ ! -x "$_UV_PIP" ]]; then _UV_PIP=uv; fi
if [[ -d "${PROJECT_DIR:-/data/work/rllm}/plugins/rllm_trace_uploader" ]]; then
    "$_UV_PIP" pip install --python "$_VENV_BIN" -q \
        "${PROJECT_DIR:-/data/work/rllm}/plugins/rllm_trace_uploader" \
        "${PROJECT_DIR:-/data/work/rllm}/plugins/rllm_trace_sidecar" \
        "${PROJECT_DIR:-/data/work/rllm}/plugins/rllm_sandbox_snapshot" 2>&1 | tail -5 || \
        echo "[full] WARN: observability plugin install failed (proceeding anyway)"
else
    echo "[full] SKIP observability plugins (plugins/ dir not present)"
fi

# --------- 2. Fix torch cu128 (tar name lies, packs cu130) ---------
_TORCH_VERSION=$(/tmp/uv-venv/bin/python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "missing")
if [[ "$_TORCH_VERSION" != *"cu128"* ]]; then
    echo "[full] reinstalling torch==2.11.0+cu128 (was: $_TORCH_VERSION)"
    /tmp/uv-venv/bin/uv pip install --python /tmp/uv-venv/bin/python \
        --reinstall torch==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu128
fi

# --------- 3. Apt packages ---------
if ! command -v bwrap >/dev/null 2>&1; then
    echo "[full] installing apt packages"
    apt-get update -qq
    apt-get install -y -qq bubblewrap ninja-build
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null 2>&1
    apt-get install -y -qq nodejs
    npm install -g @openai/codex >/dev/null 2>&1
fi

# --------- 4. HF cache ---------
export HF_HOME=/local-ssd/hf_cache
mkdir -p "$HF_HOME" /local-ssd/rllm_home
if [[ ! -d "$HF_HOME/hub/models--Qwen--Qwen3.5-9B" ]]; then
    echo "[full] restoring HF cache for Qwen3.5-9B"
    s5cmd cat s3://arcwm-code-us-west-2/ericzyma/tools/hf_cache_qwen3.5-9b.tar | tar xf - -C /local-ssd/
fi

# --------- 5. Environment ---------
export UV_FROZEN=1
export HF_HUB_DISABLE_XET=1
export RLLM_HOME=/local-ssd/rllm_home
export PATH="/tmp/uv-venv/bin:${PATH}"
export RLLM_API_FORMAT=responses  # Codex CLI speaks Responses API — needed for both external + verl-internal gateway

# --------- 5a. Observability: SQLite trace DB + Weave uploader + sandbox snapshots ---------
export RLLM_GATEWAY_DB_PATH="$RLLM_HOME/traces.db"
export WEAVE_PROJECT="${WEAVE_PROJECT:-${WANDB_PROJECT}}"
export RLLM_SANDBOX_SNAPSHOT_ROOT="$RLLM_HOME/workspace_snapshots"
mkdir -p "$RLLM_HOME/observability" "$RLLM_SANDBOX_SNAPSHOT_ROOT"
_VENV_SITE=$(ls -d /tmp/uv-venv/lib/python*/site-packages 2>/dev/null | head -1)
if [[ -n "$_VENV_SITE" && -d "$_VENV_SITE/nvidia/cu13/lib" ]]; then
    export LD_LIBRARY_PATH="$_VENV_SITE/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
fi

# --------- 5b. (Opt-in) install rotary-shape DIAG via in-place patch ---------
# Set RLLM_ROTARY_DIAG=1 in the submit -c "..." to enable. In-place patches
# modeling_qwen3_5.py::apply_rotary_pos_emb to log q/k/cos/sin shapes on mismatch.
# (Note: sitecustomize.py approach was tried and DOES NOT WORK in uv venv.)
if [[ -n "${RLLM_ROTARY_DIAG:-}" ]]; then
    _INPLACE="$PROJECT_DIR/cookbooks/multimodal_codex/install_rotary_diag_inplace.py"
    if [[ -f "$_INPLACE" ]]; then
        echo "[full] applying in-place DIAG patch to modeling_qwen3_5.py"
        /tmp/uv-venv/bin/python "$_INPLACE" || echo "[full] WARN: in-place patch failed"
    else
        echo "[full] WARN: RLLM_ROTARY_DIAG set but $_INPLACE missing"
    fi
fi

# --------- 5c. (Opt-in) install verl-side DIAG for packing/log_prob path ---------
# Set VERL_DIAG=1 in the submit -c "..." to enable. Patches verl vendored code
# in-place. At training time also set VERL_DIAG=1 so the prints actually fire.
if [[ -n "${VERL_DIAG:-}" ]]; then
    _VERL_INPLACE="$PROJECT_DIR/cookbooks/multimodal_codex/install_verl_diag_inplace.py"
    if [[ -f "$_VERL_INPLACE" ]]; then
        echo "[full] applying in-place VERL_DIAG patch"
        /tmp/uv-venv/bin/python "$_VERL_INPLACE" || echo "[full] WARN: VERL DIAG patch failed"
    fi
fi

VENV_PY=/tmp/uv-venv/bin/python

# --------- 6. Prepare data ---------
echo "[full] preparing data (TRAIN_SIZE=$MM_CODEX_TRAIN_SIZE)"
"$VENV_PY" -m cookbooks.multimodal_codex.prepare_data

# --------- 7. Cleanup + checkpoint S3 sync trap ---------
CKPT_SYNC_PID=""
UPLOADER_PID=""
trap '
    kill ${CKPT_SYNC_PID:-} 2>/dev/null || true
    kill ${UPLOADER_PID:-} 2>/dev/null || true
    if [[ -d "$LOG_ROOT/exp" ]]; then
        echo "[full] final checkpoint sync to $CKPT_S3/"
        aws s3 sync "$LOG_ROOT/exp/" "$CKPT_S3/exp/" --quiet || true
        aws s3 sync "$LOG_ROOT/" "$CKPT_S3/logs/" --exclude "exp/*" --quiet || true
    fi
    if [[ -f "$RLLM_GATEWAY_DB_PATH" ]]; then
        echo "[full] final trace DB sync to $CKPT_S3/traces.db"
        aws s3 cp "$RLLM_GATEWAY_DB_PATH" "$CKPT_S3/traces.db" --quiet || true
    fi
    if [[ -d "$RLLM_SANDBOX_SNAPSHOT_ROOT" ]]; then
        echo "[full] final workspace snapshots sync"
        aws s3 sync "$RLLM_SANDBOX_SNAPSHOT_ROOT/" "$CKPT_S3/workspace_snapshots/" --quiet || true
    fi
' EXIT

# --------- 8. Background checkpoint + trace-DB + workspace S3 sync (every 60s) ---------
(
    while true; do
        sleep 60
        if [[ -d "$LOG_ROOT/exp" ]]; then
            aws s3 sync "$LOG_ROOT/exp/" "$CKPT_S3/exp/" --quiet || true
        fi
        if [[ -f "$RLLM_GATEWAY_DB_PATH" ]]; then
            aws s3 cp "$RLLM_GATEWAY_DB_PATH" "$CKPT_S3/traces.db" --quiet || true
        fi
        if [[ -d "$RLLM_SANDBOX_SNAPSHOT_ROOT" ]]; then
            aws s3 sync "$RLLM_SANDBOX_SNAPSHOT_ROOT/" "$CKPT_S3/workspace_snapshots/" --quiet || true
        fi
    done
) &
CKPT_SYNC_PID=$!
echo "[full] background sync started (pid=$CKPT_SYNC_PID → $CKPT_S3 [exp/, traces.db, workspace_snapshots/])"

# --------- 8.5. Trace uploader daemon (SQLite → W&B Weave, every 60s) ---------
if [[ -n "${WANDB_API_KEY:-}" && -n "${WEAVE_PROJECT:-}" ]]; then
    echo "[full] starting trace uploader daemon → Weave project=$WEAVE_PROJECT"
    "$VENV_PY" -m rllm_trace_uploader.cli daemon \
        --db-path "$RLLM_GATEWAY_DB_PATH" \
        --project "$WEAVE_PROJECT" \
        --sidecar-root "$RLLM_HOME/observability" \
        --state-path "$RLLM_HOME/trace_uploader_state.txt" \
        --interval 60 \
        > "$LOG_ROOT/uploader.log" 2>&1 &
    UPLOADER_PID=$!
    echo "[full] uploader pid=$UPLOADER_PID (log: $LOG_ROOT/uploader.log)"
else
    echo "[full] SKIP uploader daemon (WANDB_API_KEY or WEAVE_PROJECT unset)"
fi

# --------- 9. verl unified training on GPU 0-7 ---------
echo "[full] starting verl UNIFIED training on GPU 0-7 (log: $LOG_ROOT/train.log)"
echo "[full] hparams: LR=$LR ROLLOUT_N=$ROLLOUT_N PROMPT=$MAX_PROMPT_LEN RESP=$MAX_RESPONSE_LEN TRAIN_SIZE=$MM_CODEX_TRAIN_SIZE"
# Use launcher wrapper that imports observability plugins (sidecar + snapshot)
# before delegating to train.py — plugins install their monkey-patches on import.
"$VENV_PY" cookbooks/multimodal_codex/train_with_observability.py \
    rllm/backend=verl \
    ++rllm.gateway.cumulative_token_mode=true \
    ++rllm.gateway.renderer_family=qwen3.5 \
    ++rllm.gateway.store=sqlite \
    ++rllm.gateway.db_path="$RLLM_GATEWAY_DB_PATH" \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=true \
    rllm.algorithm.use_rllm=true \
    data.train_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=${MAX_PROMPT_LEN} \
    data.max_response_length=${MAX_RESPONSE_LEN} \
    +model.name="$MODEL" \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=5120 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.enable_auto_tool_choice=true \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.tool_call_parser=qwen3_coder \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    trainer.logger="['console','wandb']" \
    trainer.project_name=${WANDB_PROJECT} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.val_before_train=false \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=999 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.default_local_dir="$LOG_ROOT/exp" \
    trainer.default_hdfs_dir=null \
    trainer.resume_mode=auto \
    2>&1 | tee "$LOG_ROOT/train.log"

echo "[full] training done — logs at $LOG_ROOT, checkpoints at $CKPT_S3"
