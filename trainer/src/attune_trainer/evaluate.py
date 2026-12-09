"""Score a GGUF model on held-out samples with the app's own engine."""

from pathlib import Path

import numpy as np

from .normalize import normalize_text


def _edits(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (same algorithm as Rust `voice::wer`)."""
    prev = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        cur = [i] * (len(hyp) + 1)
        for j in range(1, len(hyp) + 1):
            sub = prev[j - 1] + (ref[i - 1] != hyp[j - 1])
            cur[j] = min(sub, prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[len(hyp)]


def accuracy(refs: list[str], hyps: list[str]) -> float:
    """round((1 - corpus WER) * 100, 1), clamped at 0, over normalized text."""
    edits = total = 0
    for r, h in zip(refs, hyps, strict=True):
        rw, hw = normalize_text(r).split(), normalize_text(h).split()
        edits += _edits(rw, hw)
        total += len(rw)
    if total == 0:
        wer = 0.0 if edits == 0 else 1.0
    else:
        wer = edits / total
    return max(0.0, round((1.0 - wer) * 100.0, 1))


def load_pcm(path) -> np.ndarray:
    """16 kHz mono float32 PCM from a wav file."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz audio, got {sr} Hz")
    return np.ascontiguousarray(audio, dtype=np.float32)


def check_loads(gguf_path: Path) -> None:
    """Raise if transcribe-cpp cannot load `gguf_path`; frees it right away."""
    import transcribe_cpp

    with transcribe_cpp.Model(str(gguf_path)):
        pass


def score(gguf_path: Path, samples) -> float:
    import transcribe_cpp

    refs, hyps = [], []
    with transcribe_cpp.Model(str(gguf_path)) as model:
        for s in samples:
            # A fresh session per clip: the bindings do not document whether a
            # session keeps decoder context between run() calls.
            with model.session() as session:
                hyps.append(session.run(load_pcm(s.wav)).text)
            refs.append(s.text)
    return accuracy(refs, hyps)
