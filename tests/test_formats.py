from __future__ import annotations

import json

import pytest

from whisper_ghosts.cli import main
from whisper_ghosts.formats import clean_document, detect

SRT = """1
00:00:00,000 --> 00:00:04,620
Okay, let us start.
Two topics today.

2
00:01:00,000 --> 00:01:29,420
Thank you.

3
00:01:30,000 --> 00:01:32,000
See you on Thursday.
"""


def test_srt_drops_the_cue_and_renumbers():
    out, result = clean_document(SRT, "srt")
    assert out == (
        "1\n00:00:00,000 --> 00:00:04,620\nOkay, let us start.\nTwo topics today.\n\n"
        "2\n00:01:30,000 --> 00:01:32,000\nSee you on Thursday.\n"
    )
    assert result.findings[0].start == 60.0


def test_nothing_found_means_not_one_byte_changed():
    odd = "﻿7\r\n00:00:00,000 --> 00:00:01,000\r\nHello.\r\n\r\n\r\n9\r\n00:00:02,000 --> 00:00:03,000\r\nBye now."
    assert clean_document(odd, "srt")[0] == odd


def test_bom_and_crlf_survive_a_change():
    out, _ = clean_document("﻿" + SRT.replace("\n", "\r\n"), "srt")
    assert out.startswith("﻿1\r\n") and "\n" not in out.replace("\r\n", "")


def test_vtt_keeps_header_notes_and_cue_settings():
    vtt = (
        "WEBVTT\nKind: captions\n\nNOTE made by hand\n\nintro\n00:01.000 --> 00:02.000 align:start\nHello.\n\n"
        "00:03.000 --> 00:04.000\nSubtitles by the Amara.org community\n"
    )
    out, _ = clean_document(vtt, "vtt")
    assert out == vtt.split("\n\n00:03")[0] + "\n"


def test_openai_json():
    data = {
        "text": " Hello. Thank you.",
        "segments": [
            {"id": 0, "text": " Hello.", "start": 0, "end": 1, "no_speech_prob": 0.01},
            {"id": 1, "text": " Thank you.", "start": 1, "end": 3, "no_speech_prob": 0.9},
        ],
        "language": "en",
    }
    out = json.loads(clean_document(json.dumps(data), "json")[0])
    assert out == {**data, "text": " Hello.", "segments": data["segments"][:1]}


def test_whisper_cpp_json():
    rows = [
        {"offsets": {"from": 0, "to": 900}, "text": " Привет.", "tokens": [{"text": " Привет", "p": 0.9}]},
        {"offsets": {"from": 900, "to": 2000}, "text": " Спасибо.", "tokens": [{"text": " Спасибо", "p": 0.1}]},
    ]
    out = json.loads(clean_document(json.dumps({"model": {}, "transcription": rows}), "json")[0])
    assert out == {"model": {}, "transcription": rows[:1]}


@pytest.mark.parametrize(
    ("name", "text", "kind"),
    [
        ("a.SRT", "", "srt"),
        ("-", "WEBVTT\n", "vtt"),
        ("-", '{"segments": []}', "json"),
        ("-", SRT, "srt"),
        ("-", "Hi", "txt"),
    ],
)
def test_detect(name, text, kind):
    assert detect(name, text) == kind


def test_cli_output_file_and_report(tmp_path, capsys):
    source, target = tmp_path / "talk.srt", tmp_path / "out.srt"
    source.write_text(SRT, encoding="utf-8")
    assert main(["clean", str(source), "-o", str(target)]) == 0
    assert "Thank you" not in target.read_text(encoding="utf-8")
    assert source.read_text(encoding="utf-8") == SRT
    assert "0:01:00  Thank you." in capsys.readouterr().err


def test_cli_dry_run_changes_nothing_and_signals(tmp_path, capsys):
    source = tmp_path / "talk.srt"
    source.write_text(SRT, encoding="utf-8")
    assert main(["clean", str(source), "--dry-run"]) == 1
    assert source.read_text(encoding="utf-8") == SRT
    assert capsys.readouterr().out == ""


def test_cli_in_place(tmp_path):
    source = tmp_path / "talk.srt"
    source.write_text(SRT, encoding="utf-8")
    assert main(["clean", str(source), "-i", "-q"]) == 0
    assert "Thank you" not in source.read_text(encoding="utf-8")


@pytest.mark.parametrize("content", [b"{broken", b'{"other": 1}', b"\xff\xfe\x00"])
def test_cli_bad_input_is_an_error_not_a_traceback(tmp_path, capsys, content):
    source = tmp_path / "bad.json"
    source.write_bytes(content)
    assert main(["clean", str(source)]) == 2
    assert "whisper-ghosts:" in capsys.readouterr().err
