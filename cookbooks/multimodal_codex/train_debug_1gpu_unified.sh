#!/usr/bin/env bash
# 1-GPU debug-pod smoke test for mm_codex UNIFIED path (no external vLLM).
#
# Purpose: verify that CodexHarness → trainer-managed gateway → verl-internal
# vLLM rollout wiring works end-to-end. No wandb, no checkpointing — just a
# few steps to confirm workers get registered and codex requests don't 500.
#
# Layout (debug pod: 1 GPU):
#   GPU 0 : verl actor + verl-internal vLLM rollout (tp=1, hybrid engine)
#   No external vLLM. No standalone gateway process.
#   codex CLI → trainer-managed gateway (port 9090 by default,
#                cumulative_token_mode + renderer_family=qwen3.5 via hydra)
#             → verl-internal vLLM (Dynamic Worker Registration).
#
# Success criteria (grep these in stdout while running):
#   - "Registered worker ... -> http://..."   ← gateway saw verl rollout
#   - "weight_version"                        ← weight-sync stamping active
#   - reward > 0 at step 1                    ← e2e path OK
#   - no bursts of "500 Internal|timeout|Connection refused"
#
# Logs: /local-ssd/mm-debug-1gpu/train.log
set -euo pipefail

# Stable hparams inherited from baseline B (mm-24h-b) — do not raise LR.
: "${ROLLOUT_N:=5}"
: "${MAX_PROMPT_LEN:=16384}"      # workaround verl NT ragged_idx bug
: "${MAX_RESPONSE_LEN:=4096}"
: "${MAX_MODEL_LEN:=32768}"
: "${GPU_MEM_UTIL:=0.6}"
: "${LR:=5e-6}"                   # baseline B validated; 2e-5 mode collapses

# Debug-scale overrides
: "${MM_CODEX_TRAIN_SIZE:=8}"
: "${TRAIN_BATCH_SIZE:=2}"
: "${VAL_BATCH_SIZE:=2}"
: "${TOTAL_EPOCHS:=1}"
: "${SAVE_FREQ:=999}"             # do not save
: "${EXPERIMENT_NAME:=mm-debug-1gpu-unified}"
export MM_CODEX_TRAIN_SIZE

: "${PROJECT_DIR:=/data/work/rllm}"
: "${MODEL:=Qwen/Qwen3.5-9B}"
: "${LOG_ROOT:=/local-ssd/mm-debug-1gpu}"

mkdir -p "$LOG_ROOT"
cd "$PROJECT_DIR"

# --------- 0. Import AWS creds if SSH shell (no-op if PID 1 already has them) ---------
if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then
    eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(AWS_|KOALA_|S3_)' | sed 's/^/export /')"
fi

# --------- 1. venv restore (skip if already present) ---------
if [[ ! -x /tmp/uv-venv/bin/python ]]; then
    echo "[debug] restoring rllm-venv-cu128 from S3"
    rm -rf /tmp/uv-venv
    s5cmd cat s3://arcwm-code-us-west-2/ericzyma/tools/rllm-venv-cu128.tar | tar xf - -C /tmp/
fi

# --------- 2. Fix torch cu128 (tar name lies, packs cu130) ---------
_TORCH_VERSION=$(/tmp/uv-venv/bin/python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "missing")
if [[ "$_TORCH_VERSION" != *"cu128"* ]]; then
    echo "[debug] reinstalling torch==2.11.0+cu128 (was: $_TORCH_VERSION)"
    /tmp/uv-venv/bin/uv pip install --python /tmp/uv-venv/bin/python \
        --reinstall torch==2.11.0 \
        --index-url https://download.pytorch.org/whl/cu128
fi

# --------- 3. Apt packages ---------
if ! command -v bwrap >/dev/null 2>&1; then
    echo "[debug] installing apt packages"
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
    echo "[debug] restoring HF cache for Qwen3.5-9B"
    s5cmd cat s3://arcwm-code-us-west-2/ericzyma/tools/hf_cache_qwen3.5-9b.tar | tar xf - -C /local-ssd/
fi

# --------- 5. Environment ---------
export UV_FROZEN=1
export HF_HUB_DISABLE_XET=1
export RLLM_HOME=/local-ssd/rllm_home
export PATH="/tmp/uv-venv/bin:${PATH}"
export RLLM_API_FORMAT=responses  # codex CLI speaks Responses API
_VENV_SITE=$(ls -d /tmp/uv-venv/lib/python*/site-packages 2>/dev/null | head -1)
if [[ -n "$_VENV_SITE" && -d "$_VENV_SITE/nvidia/cu13/lib" ]]; then
    export LD_LIBRARY_PATH="$_VENV_SITE/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
fi

VENV_PY=/tmp/uv-venv/bin/python

# --------- 6. Prepare data ---------
echo "[debug] preparing data (TRAIN_SIZE=$MM_CODEX_TRAIN_SIZE)"
"$VENV_PY" -m cookbooks.multimodal_codex.prepare_data

# --------- 7. verl unified training on GPU 0 ---------
echo "[debug] starting verl UNIFIED training on GPU 0 (log: $LOG_ROOT/train.log)"
echo "[debug] hparams: LR=$LR ROLLOUT_N=$ROLLOUT_N PROMPT=$MAX_PROMPT_LEN RESP=$MAX_RESPONSE_LEN BS=$TRAIN_BATCH_SIZE"
"$VENV_PY" cookbooks/multimodal_codex/train.py \
    rllm/backend=verl \
    ++rllm.gateway.cumulative_token_mode=true \
    ++rllm.gateway.renderer_family=qwen3.5 \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=true \
    rllm.algorithm.use_rllm=true \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.val_batch_size=${VAL_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LEN} \
    data.max_response_length=${MAX_RESPONSE_LEN} \
    +model.name="$MODEL" \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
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
    trainer.logger="['console']" \
    trainer.project_name=mmcodex-debug \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.val_before_train=false \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=999 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.default_local_dir="$LOG_ROOT/exp" \
    trainer.default_hdfs_dir=null \
    trainer.resume_mode=auto \
    2>&1 | tee "$LOG_ROOT/train.log"

echo "[debug] === training exited === (log: $LOG_ROOT/train.log)"
