import json
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf

FIXTURES = Path(__file__).parent / "fixtures"
TINY = "openai/whisper-tiny.en"
STAGES = {"setup", "download", "train", "convert", "evaluate"}

# (start_s, end_s, text) cut from fleurs-en.wav (see fixtures/README.md).
CLIPS = [
    (0.00, 2.26, "However, due"),
    (2.26, 3.28, "to the slow communication"),
    (3.28, 4.46, "channels,"),
    (4.46, 5.52, "styles in the"),
    (5.52, 6.42, "West could lag"),
    (6.42, 7.40, "behind by"),
    (7.40, 8.48, "25 to 30"),
    (8.48, 10.56, "years."),
]
TEST_IDX = {1, 4}


def _clips(tmp_path):
    audio, sr = sf.read(FIXTURES / "fleurs-en.wav", dtype="float32")
    assert sr == 16000
    d = tmp_path / "clips"
    d.mkdir()
    train, test = [], []
    for i, (a, b, text) in enumerate(CLIPS):
        p = d / f"clip{i}.wav"
        sf.write(p, audio[int(a * sr):int(b * sr)], sr, subtype="PCM_16")
        (test if i in TEST_IDX else train).append({"wav": str(p), "text": text})
    return train, test


def _job(tmp_path, current, out_dir):
    train, test = _clips(tmp_path)
    p = tmp_path / "job.json"
    p.write_text(json.dumps({
        "job_id": "j1", "base_model": TINY, "train": train, "test": test,
        "current_model_path": str(current), "output_dir": str(out_dir), "epochs": 1,
    }))
    return p


def _run(job_path, timeout=120):
    r = subprocess.run(
        [sys.executable, "-m", "attune_trainer.cli", "train", "--job", str(job_path)],
        capture_output=True, text=True, timeout=timeout,
    )
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    events = [json.loads(l) for l in lines]  # every stdout line must be JSON
    assert events, r.stderr
    return r, events


def test_cancel_file_stops_with_cancelled(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "CANCEL").write_text("")
    r, events = _run(_job(tmp_path, tmp_path / "current.gguf", out))
    assert r.returncode != 0
    assert events[-1]["event"] == "error" and events[-1]["code"] == "cancelled", events


def test_missing_current_model_is_eval_failed(tmp_path):
    r, events = _run(_job(tmp_path, tmp_path / "missing.gguf", tmp_path / "out"))
    assert r.returncode != 0
    last = events[-1]
    assert last["event"] == "error" and last["code"] == "eval_failed", events
    assert "missing.gguf" in last["message"]


@pytest.mark.slow
def test_tiny_end_to_end(tmp_path):
    import transcribe_cpp
    from attune_trainer.convert import to_gguf
    from attune_trainer.train import download_base

    current = to_gguf(download_base(TINY), tmp_path / "current.gguf")
    out = tmp_path / "out"
    r, events = _run(_job(tmp_path, current, out), timeout=3600)
    assert r.returncode == 0, r.stderr[-4000:]
    print(*[l for l in r.stderr.splitlines() if l.startswith("train: ")])  # timing, see -s

    for ev in events[:-1]:
        assert ev["event"] == "progress", ev
        assert ev["stage"] in STAGES
        assert 0.0 <= ev["pct"] <= 100.0
    assert [s for s in STAGES if s not in {e["stage"] for e in events[:-1]}] == []

    done = events[-1]
    assert done["event"] == "done", events
    gguf = Path(done["gguf_path"])
    assert gguf.is_absolute() and gguf == (out / "attune-voice-candidate.gguf").resolve()
    with transcribe_cpp.Model(str(gguf)):
        pass
    assert (tmp_path / "base-whisper-tiny.en.gguf").is_file()
    assert done["base_model"] == TINY
    for k in ("accuracy_before", "accuracy_base", "accuracy_after"):
        assert 0.0 <= done[k] <= 100.0, done
