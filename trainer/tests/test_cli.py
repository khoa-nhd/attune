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
