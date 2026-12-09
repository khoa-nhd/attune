"""JSON-lines protocol on stdout. Everything else must go to stderr."""

import json
import os
import sys
import time

_out = None
_claimed = False


def _real_stdout_fd():
    """1 if sys.stdout is the process's fd 1, else None (e.g. pytest capsys)."""
    try:
        return 1 if sys.stdout.fileno() == 1 else None
    except (AttributeError, OSError, ValueError):
        return None


def _set_win_stdout_handle(fd):
    """Point the Win32 STD_OUTPUT_HANDLE at the OS handle behind `fd`.

    os.dup2 only changes the C runtime fd table; native code that writes via
    GetStdHandle(STD_OUTPUT_HANDLE) would otherwise still reach the pipe.
    """
    if os.name != "nt":
        return
    import ctypes
    import msvcrt

    k32 = ctypes.windll.kernel32
    k32.SetStdHandle.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    k32.SetStdHandle(ctypes.c_ulong(-11 & 0xFFFFFFFF), msvcrt.get_osfhandle(fd))


def claim_stdout():
    """Reserve the real stdout for protocol lines; route everything else to stderr.

    When sys.stdout is the real fd 1, the isolation is fd-level: fd 1 (and on
    Windows the Win32 stdout handle) is pointed at stderr so native libraries
    cannot write into the protocol stream. Calling it again while a claim is
    active is a no-op. Returns a callable that undoes the claim.
    """
    global _out, _claimed
    if _claimed:
        return lambda: None
    _claimed = True
    prev_out, prev_sys = _out, sys.stdout
    fd = _real_stdout_fd()
    saved = None
    if fd is not None:
        sys.stdout.flush()
        saved = os.dup(1)
        os.dup2(2, 1)
        _set_win_stdout_handle(1)
        _out = os.fdopen(saved, "w", encoding="ascii", buffering=1, newline="\n")
    else:
        _out = sys.stdout
    sys.stdout = sys.stderr

    def restore():
        global _out, _claimed
        sys.stdout = prev_sys
        if saved is not None:
            _out.flush()
            os.dup2(saved, 1)
            _set_win_stdout_handle(1)
            _out.close()
        _out = prev_out
        _claimed = False

    return restore


def emit(event: str, **fields) -> None:
    out = _out or sys.stdout
    out.write(json.dumps({"event": event, **fields}, ensure_ascii=True) + "\n")
    out.flush()


class Progress:
    """Emits `progress` lines, at most one per second within a stage.

    A stage change and a stage's 100% line are always sent so the app never
    misses a transition.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._stage = None
        self._last = None

    def update(self, stage: str, pct: float, eta_s: int | None = None, message: str | None = None):
        now = self._clock()
        forced = stage != self._stage or pct >= 100.0
        if not forced and self._last is not None and now - self._last < 1.0:
            return
        self._stage, self._last = stage, now
        emit("progress", stage=stage, pct=round(float(pct), 1), eta_s=eta_s, message=message)
