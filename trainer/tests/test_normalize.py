import json
from pathlib import Path

from attune_trainer.normalize import normalize_text

CASES = Path(__file__).resolve().parents[2] / "src-tauri/resources/training/normalize_cases.json"


def test_shared_cases():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    assert cases
    for c in cases:
        assert normalize_text(c["input"]) == c["expected"], c
