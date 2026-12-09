import argparse
import json
import sys
import traceback
from pathlib import Path

from .protocol import claim_stdout, emit


def _probe(args) -> int:
    from . import probe

    device, vram, ram = probe.detect_hardware()
    tier = probe.choose_tier(device, vram, ram)
    dl = probe.needs_download(tier)
    eta = probe.estimate_eta(device, tier, args.train_audio_seconds, dl)
    emit(
        "probe",
        device=device,
        vram_gb=vram,
        ram_gb=ram,
        tier=tier,
        eta_s=eta,
        needs_download=dl,
    )
    return 0


def _train(args) -> int:
    from . import dataset

    try:
        job = dataset.load_job(Path(args.job))
    except (OSError, json.JSONDecodeError, KeyError) as e:
        traceback.print_exc()
        emit("error", code="internal", message=f"invalid job: {e!r}")
        return 1
    except ValueError as e:
        code = "no_test_data" if str(e) == "no_test_data" else "internal"
        emit("error", code=code, message=str(e))
        return 1
    try:
        emit("done", **_run_pipeline(job))
        return 0
    except StageError as e:
        if e.__cause__ is not None:
            traceback.print_exception(e.__cause__)
        emit("error", code=e.code, message=e.message)
        return 1


CANDIDATE_NAME = "attune-voice-candidate.gguf"


class StageError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def _is_oom(e: BaseException) -> bool:
    import torch

    if isinstance(e, (MemoryError, torch.cuda.OutOfMemoryError)):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def _run_pipeline(job) -> dict:
    """setup -> download -> train -> convert -> evaluate; returns `done` fields."""
    import shutil

    from . import convert, evaluate, train
    from .protocol import Progress

    out_dir = Path(job.output_dir).resolve()
    progress = Progress()

    def stage(name: str, message: str | None = None):
        if (out_dir / "CANCEL").exists():
            raise StageError("cancelled", "training was cancelled")
        progress.update(name, 0.0, None, message)

    stage("setup")
    out_dir.mkdir(parents=True, exist_ok=True)
    current = Path(job.current_model_path)
    if not current.is_file():
        raise StageError("eval_failed", f"current model not found: {current}")

    stage("download", job.base_model)
    try:
        base_dir = train.download_base(job.base_model)
    except Exception as e:
        raise StageError("base_model_download_failed", f"{job.base_model}: {e}") from e

    stage("train")
    try:
        merged = train.train_lora(job, lambda pct, eta: progress.update("train", pct, eta))
    except train.Cancelled:
        raise StageError("cancelled", "training was cancelled") from None
    except Exception as e:
        if _is_oom(e):
            raise StageError("out_of_memory", f"{type(e).__name__}: {e}") from e
        raise

    stage("convert")
    slug = job.base_model.rsplit("/", 1)[-1]
    base_gguf = out_dir.parent / f"base-{slug}.gguf"
    try:
        if not base_gguf.is_file():
            convert.to_gguf(base_dir, base_gguf)
        progress.update("convert", 50.0)
        candidate = convert.to_gguf(merged, out_dir / CANDIDATE_NAME)
    except Exception as e:
        raise StageError("convert_failed", f"{type(e).__name__}: {e}") from e
    shutil.rmtree(merged, ignore_errors=True)
    progress.update("convert", 100.0)

    scores = {}
    models = [("accuracy_before", current), ("accuracy_base", base_gguf),
              ("accuracy_after", candidate)]
    stage("evaluate")
    for i, (key, path) in enumerate(models):
        if (out_dir / "CANCEL").exists():
            raise StageError("cancelled", "training was cancelled")
        try:
            scores[key] = evaluate.score(path, job.test)
        except Exception as e:
            raise StageError("eval_failed", f"could not score {path}: {type(e).__name__}: {e}") from e
        progress.update("evaluate", (i + 1) * 100.0 / len(models))
    return {"gguf_path": str(candidate), "base_model": job.base_model, **scores}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="attune-trainer")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("probe")
    sp.add_argument("--train-audio-seconds", type=float, required=True)
    sp.set_defaults(fn=_probe)
    st = sub.add_parser("train")
    st.add_argument("--job", required=True)
    st.set_defaults(fn=_train)
    args = p.parse_args(argv)
    restore = claim_stdout()
    try:
        return args.fn(args)
    except Exception as e:
        traceback.print_exc()
        emit("error", code="internal", message=f"{type(e).__name__}: {e}")
        return 1
    finally:
        restore()


if __name__ == "__main__":
    sys.exit(main())
