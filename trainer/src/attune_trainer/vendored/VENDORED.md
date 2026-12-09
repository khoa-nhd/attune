# Vendored code

Source: https://github.com/handy-computer/transcribe.cpp
Commit: `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`
License: MIT (copied verbatim to `LICENSE` in this directory).

| file here            | upstream file                |
| -------------------- | ---------------------------- |
| `convert_whisper.py` | `scripts/convert-whisper.py` |
| `lib/__init__.py`    | `scripts/lib/__init__.py`    |
| `lib/gguf_common.py` | `scripts/lib/gguf_common.py` |
| `lib/hf_source.py`   | `scripts/lib/hf_source.py`   |

These are exactly the modules `convert-whisper.py` imports (transitively).

## Changes from upstream

- `convert-whisper.py` renamed to `convert_whisper.py` so it can be imported.
- `convert_whisper.py`: removed `sys.path.insert(0, ...)`; `from lib.X import`
  became `from .lib.X import`.
- `lib/hf_source.py`: `from lib.gguf_common import` became
  `from .gguf_common import`.
- A three-line comment naming the source, commit and license was added at the
  top of each `.py` file (after the shebang in `convert_whisper.py`).
- Line endings normalized to LF. No other changes; the GGUF format is untouched.

`attune_trainer.convert` calls `convert_whisper.convert(...)` in-process.
