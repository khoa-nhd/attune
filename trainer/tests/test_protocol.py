import json

from attune_trainer.protocol import emit


def test_emit_non_ascii_is_ascii_and_round_trips(capsys):
    msg = "Lỗi đường dẫn"
    emit("error", code="internal", message=msg)
    out = capsys.readouterr().out
    out.encode("ascii")
    assert json.loads(out)["message"] == msg
