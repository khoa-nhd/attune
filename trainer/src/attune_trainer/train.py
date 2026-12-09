"""LoRA fine-tune of Whisper on the user's recordings (spec section 6)."""

import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
LEARNING_RATE = 5e-4
WARMUP_STEPS = 10
EFFECTIVE_BATCH = 8
SEED = 42

# Everything in the base repo the converter and the processor need, minus weights
# in other frameworks (tf/flax/pytorch_model.bin).
_BASE_FILES = ["*.json", "*.txt", "model.safetensors"]
# Non-weight files copied from the base snapshot over what save_pretrained
# wrote, so the merged dir carries exactly the base model's metadata
# (mel_filters in preprocessor_config.json, generation_config.json, tokenizer).
_COPY_FROM_BASE = [
    "generation_config.json", "preprocessor_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json",
    "normalizer.json", "special_tokens_map.json",
]


class Cancelled(Exception):
    pass


def download_base(repo_id: str) -> Path:
    """Local snapshot dir of the base model (cache first, then the Hub)."""
    from huggingface_hub import snapshot_download

    try:
        d = Path(snapshot_download(repo_id, allow_patterns=_BASE_FILES, local_files_only=True))
        if all((d / f).is_file() for f in ("config.json", "tokenizer.json", "model.safetensors")):
            return d
    except Exception:
        pass
    return Path(snapshot_download(repo_id, allow_patterns=_BASE_FILES))


class ProgressCallback:
    """Reports pct/ETA per optimizer step and stops when the cancel file appears.

    Same hook names as a transformers TrainerCallback; called by `_fit`.
    """

    def __init__(self, cancel_path: Path, on_progress, clock=time.monotonic):
        self.cancel_path = Path(cancel_path)
        self.on_progress = on_progress
        self.clock = clock
        self.start = None

    def _check_cancel(self):
        if self.cancel_path.exists():
            raise Cancelled()

    def on_train_begin(self, args, state, control, **kwargs):
        self.start = self.clock()

    def on_substep_begin(self, args, state, control, **kwargs):
        """Before every micro-batch, so a cancel never waits for a full step."""
        self._check_cancel()

    def on_step_end(self, args, state, control, **kwargs):
        self._check_cancel()
        done, total = state.global_step, max(state.max_steps, 1)
        per_step = (self.clock() - self.start) / max(done, 1)
        self.on_progress(min(100.0, done * 100.0 / total), int(round(per_step * (total - done))))


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _collator(decoder_start_id: int):
    import torch

    def collate(items):
        feats = torch.tensor(np.stack([np.asarray(i["input_features"]) for i in items]))
        n = max(len(i["labels"]) for i in items)
        labels = torch.full((len(items), n), -100, dtype=torch.long)
        for k, i in enumerate(items):
            labels[k, : len(i["labels"])] = torch.tensor(i["labels"])
        # The model prepends decoder_start itself when shifting labels right.
        if (labels[:, 0] == decoder_start_id).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}

    return collate


def _fit(model, dataset, collate, epochs: int, device: str, callback) -> None:
    """AdamW + linear warmup/decay with gradient accumulation (spec section 6).

    A hand-written loop rather than transformers.Trainer: Trainer 4.49 skips
    the optimizer step entirely when an epoch has fewer batches than the
    gradient-accumulation count (small jobs), leaving the LoRA weights at zero.
    """
    import math
    from types import SimpleNamespace

    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    cuda = device == "cuda"
    batch = EFFECTIVE_BATCH if cuda else 2
    accum = EFFECTIVE_BATCH // batch
    loader = DataLoader(
        dataset, batch_size=batch, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(SEED),
    )
    n = len(loader)
    total = math.ceil(n / accum) * epochs
    model.to(device).train()  # before AdamW, so its state lives on the device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LEARNING_RATE)
    sched = get_linear_schedule_with_warmup(opt, WARMUP_STEPS, total)
    scaler = torch.amp.GradScaler("cuda") if cuda else None
    state = SimpleNamespace(global_step=0, max_steps=total)
    callback.on_train_begin(None, state, None)
    for _ in range(epochs):
        for i, b in enumerate(loader):
            callback.on_substep_begin(None, state, None)
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = model(**b).loss
            group = min(accum, n - (i // accum) * accum)  # last group may be short
            loss = loss / group
            (scaler.scale(loss) if scaler else loss).backward()
            if (i + 1) % accum and i + 1 != n:
                continue
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state.global_step += 1
            callback.on_step_end(None, state, None)


def train_lora(
    job, on_progress: Callable[[float, int | None], None], base_dir: Path | None = None
) -> Path:
    """Fine-tune `job.base_model` on `job.train`; return the merged F16 model dir.

    `base_dir` is the snapshot from `download_base`; the CLI passes it so a
    network error can only surface in the download stage.
    """
    import gc

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, set_seed

    from .dataset import WhisperSpeechDataset

    set_seed(SEED)
    out_dir = Path(job.output_dir)
    merged_dir = out_dir / "merged"
    if base_dir is None:
        base_dir = download_base(job.base_model)
    base_dir = Path(base_dir)
    processor = WhisperProcessor.from_pretrained(base_dir)
    model = WhisperForConditionalGeneration.from_pretrained(base_dir, torch_dtype=torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGETS,
    ))

    device = _device()
    t0 = time.monotonic()
    _fit(
        model, WhisperSpeechDataset(job.train, processor),
        _collator(model.config.decoder_start_token_id), job.epochs, device,
        ProgressCallback(out_dir / "CANCEL", on_progress),
    )
    elapsed = time.monotonic() - t0
    audio_s = sum(_duration(s.wav) for s in job.train)
    print(
        f"train: {elapsed:.1f} s on {device} for {audio_s:.1f} audio-s x {job.epochs} epochs "
        f"= {elapsed / max(audio_s * job.epochs, 1e-9):.3f} s per audio-second per epoch",
        file=sys.stderr,
    )

    merged = model.merge_and_unload().to("cpu", torch.float16)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    processor.save_pretrained(merged_dir)
    for name in _COPY_FROM_BASE:
        if (base_dir / name).is_file():
            shutil.copyfile(base_dir / name, merged_dir / name)
    del model, merged
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return merged_dir


def _duration(wav: str) -> float:
    import soundfile as sf

    return sf.info(wav).duration
