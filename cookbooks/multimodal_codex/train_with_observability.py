"""Launcher: import observability plugins then delegate to train.py.

The plugins install their monkey-patches as an import side effect:
    - rllm_trace_sidecar   → patches VerlBackend.on_{train_start,batch_start,policy_updated}
    - rllm_sandbox_snapshot → patches BwrapSandbox.close

Under verl's ``AgentTrainer._train_verl`` path, training happens inside a Ray
remote actor (`TaskRunner`) — a *separate* Python process. Monkey-patches
installed in this driver process do NOT propagate to the actor, so we also
write a `.pth` file into site-packages so every Python process launched
against this venv auto-imports the plugins on startup (Ray actors included).

If either plugin is missing (dev pod without plugins installed) we log and
continue — training must never be broken by observability code.

Hydra CLI args are passed through sys.argv unchanged.
"""

from __future__ import annotations

import os
import runpy
import site
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PTH_NAME = "_rllm_observability_autoload.pth"
_PTH_CONTENT = (
    "import rllm_trace_sidecar; import rllm_sandbox_snapshot  "
    "# auto-load observability plugins (written by train_with_observability.py)\n"
)


def _try_import(name: str) -> None:
    try:
        __import__(name)
    except Exception as exc:  # noqa: BLE001
        print(f"[observability] {name} import failed (non-fatal): {exc}", file=sys.stderr)


def _install_autoload_pth() -> None:
    """Write a .pth so subprocess/ray-actor Python invocations auto-import our
    plugins. Idempotent: overwrite is safe. Failure is logged but non-fatal."""
    # Candidate site-packages dirs — prefer the venv's own site-packages.
    candidates: list[str] = []
    try:
        candidates.extend(site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    # Fallback: derive from sys.executable.
    exe = sys.executable
    if exe:
        parent = os.path.dirname(os.path.dirname(exe))
        for py in ("python3.13", "python3.12", "python3.11", "python3"):
            candidate = os.path.join(parent, "lib", py, "site-packages")
            if os.path.isdir(candidate) and candidate not in candidates:
                candidates.append(candidate)
    for sp in candidates:
        try:
            pth_path = os.path.join(sp, _PTH_NAME)
            with open(pth_path, "w") as f:
                f.write(_PTH_CONTENT)
            print(f"[observability] wrote autoload pth: {pth_path}", file=sys.stderr)
            return
        except OSError as exc:
            print(f"[observability] could not write {sp}: {exc}", file=sys.stderr)
    print("[observability] WARN: no writable site-packages found for autoload pth", file=sys.stderr)


_install_autoload_pth()
_try_import("rllm_trace_sidecar")
_try_import("rllm_sandbox_snapshot")

# Delegate to train.py preserving argv.
sys.argv[0] = os.path.join(_HERE, "train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
