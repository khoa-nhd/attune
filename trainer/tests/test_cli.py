import json
import subprocess
import sys


def test_probe_prints_single_json_line():
    r = subprocess.run(
        [sys.executable, "-m", "attune_trainer.cli", "probe", "--train-audio-seconds", "300"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert len(lines) == 1
    ev = json.loads(lines[0])
    assert ev["event"] == "probe"
    assert ev["device"] in ("cuda", "mps", "cpu")
    assert ev["tier"] in ("small_en", "base_en", "vocab_only")
    assert isinstance(ev["eta_s"], int) and isinstance(ev["needs_download"], bool)
    assert isinstance(ev["ram_gb"], float)
    assert ev["vram_gb"] is None or isinstance(ev["vram_gb"], float)


def _run_train(job_path):
    return subprocess.run(
        [sys.executable, "-m", "attune_trainer.cli", "train", "--job", str(job_path)],
        capture_output=True, text=True, timeout=120,
    )


def _single_error(r):
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert len(lines) == 1, r.stdout
    ev = json.loads(lines[0])
    assert ev["event"] == "error"
    return ev


def test_train_missing_job_file_is_internal_error(tmp_path):
    r = _run_train(tmp_path / "nope.json")
    assert r.returncode != 0
    assert _single_error(r)["code"] == "internal"


def test_train_bad_json_is_internal_error(tmp_path):
    p = tmp_path / "job.json"
    p.write_text("{not json")
    r = _run_train(p)
    assert r.returncode != 0
    assert _single_error(r)["code"] == "internal"


def test_train_empty_train_list_emits_error(tmp_path):
    p = tmp_path / "job.json"
    p.write_text(json.dumps({
        "job_id": "j", "base_model": "openai/whisper-base.en",
        "train": [], "test": [{"wav": "a.wav", "text": "x"}],
        "current_model_path": "m", "output_dir": str(tmp_path), "epochs": 5,
    }))
    r = _run_train(p)
    assert r.returncode != 0
    ev = _single_error(r)
    assert "no_train_data" in ev["message"]


def test_stray_print_does_not_reach_stdout(tmp_path, monkeypatch, capsys):
    from attune_trainer import cli, dataset

    def noisy(path):
        print("STRAY LIBRARY OUTPUT")
        raise ValueError("no_train_data")

    monkeypatch.setattr(dataset, "load_job", noisy)
    assert cli.main(["train", "--job", str(tmp_path / "j.json")]) == 1
    out = capsys.readouterr().out
    assert "STRAY" not in out
    lines = [l for l in out.splitlines() if l.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["event"] == "error"
