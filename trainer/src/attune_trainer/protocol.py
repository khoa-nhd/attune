"""JSON-lines protocol on stdout. Everything else must go to stderr."""

import json
import sys

_out = None


def claim_stdout():
    """Reserve the real stdout for protocol lines; route sys.stdout to stderr.

    Returns a callable that undoes this.
    """
    global _out
    prev_out, prev_sys = _out, sys.stdout
    _out = sys.stdout
    sys.stdout = sys.stderr

    def restore():
        global _out
        sys.stdout = prev_sys
        _out = prev_out

    return restore


def emit(event: str, **fields) -> None:
    out = _out or sys.stdout
    out.write(json.dumps({"event": event, **fields}, ensure_ascii=True) + "\n")
    out.flush()
