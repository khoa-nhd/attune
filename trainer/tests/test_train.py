from types import SimpleNamespace

import pytest

from attune_trainer.train import Cancelled, ProgressCallback


def _state(step, max_steps):
    return SimpleNamespace(global_step=step, max_steps=max_steps)


def test_callback_reports_pct_and_eta(tmp_path):
    calls = []
    t = iter([100.0, 102.0])
    cb = ProgressCallback(tmp_path / "CANCEL", lambda p, e: calls.append((p, e)), clock=lambda: next(t))
    cb.on_train_begin(None, _state(0, 4), None)
    cb.on_step_end(None, _state(1, 4), None)
    assert calls == [(25.0, 6)]  # 2 s per step, 3 steps left


def test_callback_raises_cancelled_when_cancel_file_exists(tmp_path):
    (tmp_path / "CANCEL").write_text("")
    cb = ProgressCallback(tmp_path / "CANCEL", lambda p, e: None)
    cb.on_train_begin(None, _state(0, 4), None)
    with pytest.raises(Cancelled):
        cb.on_step_end(None, _state(1, 4), None)
