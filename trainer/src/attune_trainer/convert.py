"""HF Whisper directory -> GGUF, via the vendored transcribe.cpp converter."""

import json
import os
from pathlib import Path

# (d_model, encoder_layers) -> size name of the stock Whisper checkpoints.
_SIZES = {(384, 4): "tiny", (512, 6): "base", (768, 12): "small", (1024, 24): "medium"}
_EN_VOCAB = 51864  # English-only (.en) checkpoints; multilingual ones have 51865


def variant_for(model_dir: Path) -> str:
    """The converter's variant slug (e.g. "whisper-small.en") from config.json."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    size = _SIZES.get((cfg["d_model"], cfg["encoder_layers"]))
    if size is None:
        raise ValueError(f"unsupported Whisper size: d_model={cfg['d_model']}")
    return f"whisper-{size}" + (".en" if cfg["vocab_size"] == _EN_VOCAB else "")


def to_gguf(model_dir: Path, out_path: Path) -> Path:
    """Convert `model_dir` to `out_path` atomically; return the absolute path."""
    from .vendored import convert_whisper

    model_dir, out_path = Path(model_dir), Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part")
    variant = variant_for(model_dir)
    try:
        convert_whisper.convert(model_dir, tmp, variant, repo_id=f"openai/{variant}")
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path
