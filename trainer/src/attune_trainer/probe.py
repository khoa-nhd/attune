BASE_MODELS = {
    "small_en": "openai/whisper-small.en",
    "base_en": "openai/whisper-base.en",
}

_K = {
    ("cuda", "small_en"): 0.15,
    ("cuda", "base_en"): 0.06,
    ("mps", "small_en"): 0.6,
    ("mps", "base_en"): 0.25,
    ("cpu", "small_en"): 2.5,
    ("cpu", "base_en"): 0.8,
}


def choose_tier(device: str, vram_gb: float | None, ram_gb: float) -> str:
    if device == "cuda" and vram_gb is not None and vram_gb >= 4:
        return "small_en"
    if device != "cuda" and ram_gb >= 16:  # mps / cpu-only with enough RAM
        return "small_en"
    if ram_gb >= 8:
        return "base_en"
    return "vocab_only"


def estimate_eta(device: str, tier: str, train_audio_s: float, needs_download: bool) -> int:
    if tier == "vocab_only":
        return 0
    k = _K[(device, tier)]
    eta = 120 + train_audio_s * 5 * k
    if needs_download:
        eta += 600
    return int(round(eta))


def detect_hardware() -> tuple[str, float | None, float]:
    import psutil
    import torch

    ram_gb = psutil.virtual_memory().total / 1024**3
    if torch.cuda.is_available():
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return "cuda", float(vram), float(ram_gb)
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps", None, float(ram_gb)
    return "cpu", None, float(ram_gb)


def needs_download(tier: str) -> bool:
    model_id = BASE_MODELS.get(tier)
    if model_id is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(model_id, "model.safetensors")
    return not isinstance(cached, str)
