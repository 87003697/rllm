"""U.5-U.6 — unit tests for rllm_trace_sidecar."""

from __future__ import annotations

import os


def test_atomic_write(tmp_path, monkeypatch) -> None:
    """U.5: _atomic_write uses .tmp + rename."""
    monkeypatch.setenv("RLLM_HOME", str(tmp_path))

    # Re-import to pick up new RLLM_HOME
    import importlib
    import rllm_trace_sidecar

    importlib.reload(rllm_trace_sidecar)

    target = str(tmp_path / "out.txt")
    rllm_trace_sidecar._atomic_write(target, "42")

    with open(target) as f:
        assert f.read() == "42"
    assert not os.path.exists(target + ".tmp")


def test_monkey_patch_installed(monkeypatch, tmp_path) -> None:
    """U.6: after import, VerlBackend.on_batch_start is wrapped (identity changes).

    We patch out `rllm.trainer.verl.verl_backend` before importing the plugin so
    the test doesn't require the real verl stack to be importable.
    """
    import sys
    import types

    # Fake VerlBackend module — plugin will patch this fake.
    class _FakeState:
        global_step = 0

    async def _fake_on_train_start(self, s):
        return "orig_train_start"

    async def _fake_on_batch_start(self, s):
        return "orig_batch_start"

    async def _fake_on_policy_updated(self, s):
        return "orig_policy_updated"

    fake_backend = type(
        "VerlBackend",
        (),
        {
            "on_train_start": _fake_on_train_start,
            "on_batch_start": _fake_on_batch_start,
            "on_policy_updated": _fake_on_policy_updated,
        },
    )

    # Build the fake `rllm.trainer.verl.verl_backend` module chain
    fake_module = types.ModuleType("rllm.trainer.verl.verl_backend")
    fake_module.VerlBackend = fake_backend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rllm", types.ModuleType("rllm"))
    monkeypatch.setitem(sys.modules, "rllm.trainer", types.ModuleType("rllm.trainer"))
    monkeypatch.setitem(sys.modules, "rllm.trainer.verl", types.ModuleType("rllm.trainer.verl"))
    monkeypatch.setitem(sys.modules, "rllm.trainer.verl.verl_backend", fake_module)
    monkeypatch.setenv("RLLM_HOME", str(tmp_path))

    # Now reload the plugin
    import importlib
    import rllm_trace_sidecar

    importlib.reload(rllm_trace_sidecar)

    # Verify hooks got replaced
    assert fake_backend.on_train_start is not _fake_on_train_start
    assert fake_backend.on_batch_start is not _fake_on_batch_start
    assert fake_backend.on_policy_updated is not _fake_on_policy_updated

    # Verify the patched on_batch_start writes current_step.txt
    import asyncio

    state = _FakeState()
    state.global_step = 7
    asyncio.run(fake_backend.on_batch_start(fake_backend(), state))

    step_path = tmp_path / "observability" / "current_step.txt"
    assert step_path.exists()
    assert step_path.read_text() == "7"


def test_wandb_run_id_lazy_retry(monkeypatch, tmp_path) -> None:
    """Regression: if wandb.run is None at on_train_start (verl inits wandb
    later), the patched on_batch_start should retry the wandb_run_id write
    on each batch until it succeeds.
    """
    import sys
    import types

    class _FakeState:
        global_step = 0

    async def _fake_on_train_start(self, s): pass
    async def _fake_on_batch_start(self, s): pass
    async def _fake_on_policy_updated(self, s): pass

    fake_backend = type("VerlBackend", (), {
        "on_train_start": _fake_on_train_start,
        "on_batch_start": _fake_on_batch_start,
        "on_policy_updated": _fake_on_policy_updated,
    })
    fake_module = types.ModuleType("rllm.trainer.verl.verl_backend")
    fake_module.VerlBackend = fake_backend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rllm", types.ModuleType("rllm"))
    monkeypatch.setitem(sys.modules, "rllm.trainer", types.ModuleType("rllm.trainer"))
    monkeypatch.setitem(sys.modules, "rllm.trainer.verl", types.ModuleType("rllm.trainer.verl"))
    monkeypatch.setitem(sys.modules, "rllm.trainer.verl.verl_backend", fake_module)
    monkeypatch.setenv("RLLM_HOME", str(tmp_path))

    # Fake wandb where run starts as None then becomes populated later.
    class _FakeRun:
        entity = "me"; project = "proj"; id = "abc123"

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.run = None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    import importlib
    import rllm_trace_sidecar

    importlib.reload(rllm_trace_sidecar)

    import asyncio

    state = _FakeState()
    run_path = tmp_path / "observability" / "wandb_run_id.txt"

    # on_train_start with wandb.run=None → file not created
    asyncio.run(fake_backend.on_train_start(fake_backend(), state))
    assert not run_path.exists()

    # on_batch_start with wandb.run still None → still not created
    state.global_step = 1
    asyncio.run(fake_backend.on_batch_start(fake_backend(), state))
    assert not run_path.exists(), "sidecar should NOT create file while wandb.run is None"

    # wandb.init() happens (simulated): wandb.run is now non-None
    fake_wandb.run = _FakeRun()  # type: ignore[attr-defined]

    # Next batch call triggers the lazy retry → file appears
    state.global_step = 2
    asyncio.run(fake_backend.on_batch_start(fake_backend(), state))
    assert run_path.exists()
    assert run_path.read_text() == "me/proj/abc123"

    # Idempotency: once file exists, further batch calls short-circuit.
    # Change fake_wandb.run to a different one — should NOT overwrite.
    class _OtherRun:
        entity = "x"; project = "y"; id = "zzz"
    fake_wandb.run = _OtherRun()  # type: ignore[attr-defined]
    state.global_step = 3
    asyncio.run(fake_backend.on_batch_start(fake_backend(), state))
    assert run_path.read_text() == "me/proj/abc123", "must not overwrite existing"
