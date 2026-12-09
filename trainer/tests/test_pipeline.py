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


def _job(tmp_path, current, out_dir, epochs=1):
    train, test = _clips(tmp_path)
    p = tmp_path / "job.json"
    p.write_text(json.dumps({
        "job_id": "j1", "base_model": TINY, "train": train, "test": test,
        "current_model_path": str(current), "output_dir": str(out_dir), "epochs": epochs,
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


def test_unloadable_current_model_is_eval_failed_before_training(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf file at all")
    r, events = _run(_job(tmp_path, bad, tmp_path / "out"))
    assert r.returncode != 0
    last = events[-1]
    assert last["event"] == "error" and last["code"] == "eval_failed", events
    assert "bad.gguf" in last["message"]
    assert "train" not in {e.get("stage") for e in events}


def test_failure_removes_merged_and_candidate_but_keeps_base_cache(tmp_path, monkeypatch, capsys):
    from attune_trainer import cli, convert, evaluate, train

    out = tmp_path / "out"
    current = tmp_path / "current.gguf"
    current.write_bytes(b"x")
    monkeypatch.setattr(evaluate, "check_loads", lambda path: None)
    monkeypatch.setattr(train, "download_base", lambda repo: tmp_path)

    def fake_train(job, on_progress, base_dir=None):
        (out / "merged").mkdir()
        return out / "merged"

    def fake_convert(model_dir, out_path):
        Path(out_path).write_bytes(b"gguf")
        if not Path(out_path).name.startswith("base-"):
            raise RuntimeError("converter exploded")
        return Path(out_path)

    monkeypatch.setattr(train, "train_lora", fake_train)
    monkeypatch.setattr(convert, "to_gguf", fake_convert)
    assert cli.main(["train", "--job", str(_job(tmp_path, current, out))]) == 1
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert last["code"] == "convert_failed", last
    assert not (out / "merged").exists()
    assert not (out / "attune-voice-candidate.gguf").exists()
    assert (tmp_path / "base-whisper-tiny.en.gguf").is_file()


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory):
    from attune_trainer.convert import to_gguf
    from attune_trainer.train import download_base

    return to_gguf(download_base(TINY), tmp_path_factory.mktemp("tiny") / "current.gguf")


def _tensors(path):
    import numpy as np
    from gguf import GGUFReader

    return {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(str(path)).tensors}


@pytest.mark.slow
def test_tiny_end_to_end(tmp_path, tiny_gguf):
    import transcribe_cpp

    out = tmp_path / "out"
    # 5 epochs = 5 optimizer steps: past the first (LR 0) warmup step.
    r, events = _run(_job(tmp_path, tiny_gguf, out, epochs=5), timeout=3600)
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
    base = tmp_path / "base-whisper-tiny.en.gguf"
    assert base.is_file()
    assert not (out / "merged").exists()
    assert done["base_model"] == TINY
    for k in ("accuracy_before", "accuracy_base", "accuracy_after"):
        assert 0.0 <= done[k] <= 100.0, done

    # Training must reach the GGUF: LoRA-targeted weights move, others don't.
    assert gguf.read_bytes() != base.read_bytes()
    a, b = _tensors(base), _tensors(gguf)
    assert set(a) == set(b)
    assert (a["enc.blocks.0.attn.q.weight"] != b["enc.blocks.0.attn.q.weight"]).any()
    assert (a["dec.token_embd.weight"] == b["dec.token_embd.weight"]).all()


@pytest.mark.slow
def test_training_changes_targeted_weights_only(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from attune_trainer import dataset, train

    monkeypatch.setattr(train, "WARMUP_STEPS", 0)
    job = dataset.load_job(_job(tmp_path, tmp_path / "unused.gguf", tmp_path / "out", epochs=2))
    base_dir = train.download_base(TINY)
    merged = train.train_lora(job, lambda pct, eta: None, base_dir=base_dir)
    a = load_file(str(base_dir / "model.safetensors"))
    b = load_file(str(merged / "model.safetensors"))
    q = "model.encoder.layers.0.self_attn.q_proj.weight"
    emb = "model.decoder.embed_tokens.weight"
    assert b[q].dtype == b[emb].dtype == __import__("torch").float16
    assert not (a[q].half() == b[q]).all()
    assert (a[emb].half() == b[emb]).all()


@pytest.mark.slow
def test_cancel_during_training_is_cancelled_and_leaves_no_candidate(
    tmp_path, tiny_gguf, monkeypatch, capsys
):
    from attune_trainer import cli, dataset, train

    out = tmp_path / "out"
    begin = train.ProgressCallback.on_train_begin
    getitem = dataset.WhisperSpeechDataset.__getitem__
    loaded = []

    def counting_getitem(self, i):
        loaded.append(i)
        return getitem(self, i)

    monkeypatch.setattr(dataset.WhisperSpeechDataset, "__getitem__", counting_getitem)

    def begin_then_cancel(self, *a, **k):
        begin(self, *a, **k)
        (out / "CANCEL").write_text("")

    monkeypatch.setattr(train.ProgressCallback, "on_train_begin", begin_then_cancel)
    assert cli.main(["train", "--job", str(_job(tmp_path, tiny_gguf, out))]) == 1
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert last["event"] == "error" and last["code"] == "cancelled", last
    assert not (out / "attune-voice-candidate.gguf").exists()
    assert not (out / "merged").exists()
    # Checked per micro-batch: stops at the first batch of 2, not at the end
    # of the first optimizer step (which needs all 3 batches of the epoch).
    assert len(loaded) <= 2, loaded
