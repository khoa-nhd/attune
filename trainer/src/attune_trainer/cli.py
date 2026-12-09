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
        dataset.load_job(Path(args.job))
    except (OSError, json.JSONDecodeError, KeyError) as e:
        traceback.print_exc()
        emit("error", code="internal", message=f"invalid job: {e!r}")
        return 1
    except ValueError as e:
        code = "no_test_data" if str(e) == "no_test_data" else "internal"
        emit("error", code=code, message=str(e))
        return 1
    emit("error", code="internal", message="not implemented")  # replaced in Task 7
    return 1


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
