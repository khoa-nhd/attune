import json

from attune_trainer.protocol import emit


def test_emit_non_ascii_is_ascii_and_round_trips(capsys):
    msg = "Lỗi đường dẫn"
    emit("error", code="internal", message=msg)
    out = capsys.readouterr().out
    out.encode("ascii")
    assert json.loads(out)["message"] == msg


def test_claim_stdout_twice_is_noop(capsys):
    from attune_trainer.protocol import claim_stdout

    restore1 = claim_stdout()
    try:
        restore2 = claim_stdout()
        emit("progress", stage="setup")  # must still reach the protocol stdout
        restore2()  # no-op: the first claim stays active
        emit("progress", stage="train")
    finally:
        restore1()
    cap = capsys.readouterr()
    assert [json.loads(l)["stage"] for l in cap.out.splitlines()] == ["setup", "train"]
    assert "progress" not in cap.err


def test_c_level_write_does_not_reach_protocol_stdout(tmp_path):
    import subprocess
    import sys

    script = (
        "import os, sys\n"
        "from attune_trainer import cli, dataset\n"
        "def noisy(path):\n"
        "    os.write(1, b'C-LEVEL NOISE\\n')\n"
        "    raise ValueError('no_train_data')\n"
        "dataset.load_job = noisy\n"
        "sys.exit(cli.main(['train', '--job', 'x.json']))\n"
    )
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert "Traceback" not in r.stderr, r.stderr
    assert "C-LEVEL" not in r.stdout
    assert "C-LEVEL" in r.stderr
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["event"] == "error"


def test_progress_throttles_to_one_line_per_second(capsys):
    from attune_trainer.protocol import Progress

    now = [0.0]
    p = Progress(clock=lambda: now[0])
    p.update("train", 10.0, 50)
    now[0] = 0.5
    p.update("train", 20.0, 40)   # dropped: < 1 s since the last line
    p.update("convert", 0.0)      # stage change: always sent
    now[0] = 0.6
    p.update("convert", 100.0)    # stage end: always sent
    now[0] = 0.7
    p.update("convert", 50.0)     # dropped
    now[0] = 1.7
    p.update("convert", 60.0)
    evs = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [(e["stage"], e["pct"]) for e in evs] == [
        ("train", 10.0), ("convert", 0.0), ("convert", 100.0), ("convert", 60.0)
    ]
    assert evs[0]["eta_s"] == 50 and evs[1]["eta_s"] is None and evs[0]["message"] is None
