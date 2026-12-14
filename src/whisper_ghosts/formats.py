"""Read and write transcripts without disturbing what we did not touch."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .core import Result, clean

_STAMP = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})"
_CUE = re.compile(rf"^\s*{_STAMP}\s*-->\s*{_STAMP}")

FORMATS = ("srt", "vtt", "json", "txt")


def detect(name: str, text: str) -> str:
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix in FORMATS:
        return suffix
    head = text.lstrip("﻿ \t\r\n")
    if head.startswith("WEBVTT"):
        return "vtt"
    if head.startswith("{"):
        return "json"
    return "srt" if any(_CUE.match(line) for line in head.splitlines()[:3]) else "txt"


def _seconds(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


def _clean_cues(text: str, numbered: bool, aggressive: bool) -> tuple[str, Result]:
    """SRT and WebVTT: blocks of lines, some of which are cues."""
    blocks = re.split(r"\n[ \t]*\n+", text.strip("\n"))
    cues = []
    for position, block in enumerate(blocks):
        lines = block.split("\n")
        for at, line in enumerate(lines[:2]):
            stamp = _CUE.match(line)
            if stamp:
                g = stamp.groups()
                cues.append(
                    {
                        "block": position,
                        "head": lines[: at + 1],
                        "text": "\n".join(lines[at + 1 :]),
                        "start": _seconds(*g[:4]),
                        "end": _seconds(*g[4:]),
                    }
                )
                break
    result = clean(cues, aggressive=aggressive)
    kept = {cue["block"]: cue for cue in result.segments}
    dropped = {cue["block"] for cue in cues} - set(kept)

    out, number = [], 0
    for position, block in enumerate(blocks):
        if position in dropped:
            continue
        if position in kept:
            cue = kept[position]
            number += 1
            head = list(cue["head"])
            if numbered and len(head) == 2:
                head[0] = str(number)
            block = "\n".join([*head, cue["text"]])
        out.append(block)
    return "\n\n".join(out) + "\n" if out else "", result


def _clean_json(text: str, aggressive: bool) -> tuple[str, Result]:
    data: Any = json.loads(text)
    if isinstance(data, list):
        result = clean(data, aggressive=aggressive)
        data = result.segments
    elif isinstance(data.get("segments"), list):  # openai-whisper, faster-whisper, whisperX
        view = data["segments"]
        result = clean(view, aggressive=aggressive)
        data = {**data, "segments": result.segments}
        if result.findings and isinstance(data.get("text"), str):
            before = "".join(s.get("text", "") for s in view).strip()
            joint = "" if before == data["text"].strip() else " "  # some exporters strip the spaces
            data["text"] = joint.join(s["text"] for s in result.segments)
    elif isinstance(data.get("transcription"), list):  # whisper.cpp, offsets in ms
        view = []
        for at, item in enumerate(data["transcription"]):
            offsets = item.get("offsets") or {}
            segment = {"at": at, "text": item.get("text", ""), "tokens": item.get("tokens")}
            if "from" in offsets and "to" in offsets:
                segment.update(start=offsets["from"] / 1000, end=offsets["to"] / 1000)
            view.append(segment)
        result = clean(view, aggressive=aggressive)
        source = data["transcription"]
        data = {**data, "transcription": [{**source[s["at"]], "text": s["text"]} for s in result.segments]}
    else:
        raise ValueError("no 'segments' or 'transcription' list in this JSON")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n", result


def clean_document(text: str, kind: str, *, aggressive: bool = False) -> tuple[str, Result]:
    """Clean a whole file. Returns the new content and what was found."""
    if kind not in FORMATS:
        raise ValueError(f"unknown format {kind!r}, expected one of {', '.join(FORMATS)}")
    bom = "﻿" if text.startswith("﻿") else ""
    crlf = "\r\n" in text
    body = text[len(bom) :].replace("\r\n", "\n")
    if kind in ("srt", "vtt"):
        out, result = _clean_cues(body, kind == "srt", aggressive)
    elif kind == "json":
        out, result = _clean_json(body, aggressive)
    else:
        result = clean(body.split("\n"), aggressive=aggressive)
        out = "\n".join(result.segments)
    if not result.findings:
        return text, result  # nothing to change: hand the file back byte for byte
    return bom + (out.replace("\n", "\r\n") if crlf else out), result
