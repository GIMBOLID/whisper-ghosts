"""Decide which segments are ghosts.

The rule of the house: losing a real "thank you" is worse than keeping a fake
one. Text that nobody says aloud (subtitle credits) goes on sight. Text that
people do say goes only when the timing or the model's own confidence shows that
nobody said it here.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any

from .phrases import CREDIT, FILLER, OUTRO, cover, matches_at, tokenize

LOOP, EMPTY = "loop", "empty"

#: First word less certain than this: the model was guessing. See README, "Evidence".
HESITANT = 0.35
#: First word at least this certain: believe it, whatever the timings look like.
CONFIDENT = 0.8
#: OpenAI's own default for "there is no speech in this window".
NO_SPEECH = 0.6
#: A few words stretched over a whole 30-second window.
WINDOW_SECONDS = 25.0
#: The same stock phrase this many times running.
REPEATED = 3
#: Any text this many segments running.
LOOP_SEGMENTS = 5

_SENTENCE_END = re.compile(r"[.!?…。！？\n♪\])»\"”]\s*$")


@dataclass(frozen=True)
class Finding:
    """One thing that was removed or shortened, and why."""

    index: int
    text: str
    kind: str
    reason: str
    start: float | None = None
    end: float | None = None
    #: What is left of the segment, or ``None`` if it was dropped whole.
    kept: str | None = None


@dataclass
class Result:
    segments: list[Any] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


# --- reading segments, whatever produced them ------------------------------


def _get(segment: Any, name: str, default: Any = None) -> Any:
    if isinstance(segment, Mapping):
        return segment.get(name, default)
    return getattr(segment, name, default)


def _with_text(segment: Any, text: str) -> Any:
    if isinstance(segment, str):
        return text
    if isinstance(segment, Mapping):
        return {**segment, "text": text}
    if hasattr(segment, "_replace"):
        return segment._replace(text=text)
    if is_dataclass(segment):
        return replace(segment, text=text)
    clone = copy.copy(segment)
    clone.text = text
    return clone


def _text(segment: Any) -> str:
    return segment if isinstance(segment, str) else (_get(segment, "text") or "")


def _first_probability(segment: Any) -> float | None:
    """Confidence in the first word, if this transcript carries it."""
    for word in _get(segment, "words") or ():  # openai-whisper, faster-whisper
        value = _get(word, "probability")  # not whisperX's "score": that rates alignment
        return None if value is None else float(value)
    for token in _get(segment, "tokens") or ():  # whisper.cpp -ojf
        if not isinstance(token, Mapping):
            return None  # openai-whisper puts bare token ids here
        if not str(token.get("text", "")).startswith("[_"):
            return None if token.get("p") is None else float(token["p"])
    return None


def _length(segment: Any) -> float | None:
    start, end = _get(segment, "start"), _get(segment, "end")
    return None if start is None or end is None else end - start


# --- evidence ---------------------------------------------------------------


def _evidence(segment: Any, run: int, best: bool, kind: str, echo: bool) -> str | None:
    """Why we believe nobody said these everyday words here."""
    # Whisper reads its own previous text: once it has invented "Продолжение следует...", it repeats
    # it with 0.95-0.99 confidence. Confidence is no alibi for an outro that echoes a removed ghost.
    if echo and kind == OUTRO:
        return "repeats the ghost before it"
    first = _first_probability(segment)
    if first is not None:
        if first < HESITANT:
            return f"model was guessing (first word at {first:.2f})"
        if first >= CONFIDENT:
            return None
    silence = _get(segment, "no_speech_prob")
    if silence is not None and silence >= NO_SPEECH:
        return f"model heard no speech (no_speech_prob {silence:.2f})"
    length = _length(segment)
    if length is not None and length >= WINDOW_SECONDS:
        return f"a few words stretched over {length:.0f} s"
    if run >= REPEATED and not best:
        return f"same phrase {run} times in a row"
    return None


# --- edits inside one segment -------------------------------------------------


def _cut_credits(text: str) -> tuple[str, str | None]:
    """Drop credits glued to the start or end of real speech."""
    cut = None
    while True:
        tokens = tokenize(text)
        words = [t.text for t in tokens]
        span = None
        for at in range(len(words)):
            opens = at == 0 or _SENTENCE_END.search(text[: tokens[at].start])
            if not opens:
                continue
            for phrase, end in matches_at(words, at):
                if phrase.kind != CREDIT:
                    continue
                last = end == len(words)
                closes = last or _SENTENCE_END.search(text[tokens[end - 1].end : tokens[end].start])
                if (last or at == 0) and closes:
                    span = at, end
                    break
            if span:
                break
        if span is None:
            return text, cut
        at, end = span
        cut = cut or text.strip()
        head = text[: tokens[at].start] if at else ""
        tail = text[tokens[end].start :] if end < len(words) else ""
        text = (head + tail).rstrip()


def _collapse_loop(text: str) -> tuple[str, int]:
    """Shorten "you you you you ..." to a single "you"."""
    tokens = tokenize(text)
    words = [t.text for t in tokens]
    for at in range(len(words)):
        for size in range(1, min(20, (len(words) - at) // 5) + 1):
            unit, count = words[at : at + size], 1
            while words[at + count * size : at + (count + 1) * size] == unit:
                count += 1
            # People do say "no no no no"; nobody says a whole clause five times.
            if count >= (8 if size < 3 else 5):
                last = at + count * size - 1
                return text[: tokens[at + size - 1].end] + text[tokens[last].end :], count
    return text, 1


def _is_empty(text: str) -> bool:
    body = [c for c in text if not c.isspace()]
    return bool(body) and all(unicodedata.category(c).startswith("P") for c in body)


# --- the pass over a transcript ------------------------------------------------


def _runs(segments: Sequence[Any]) -> list[tuple[int, bool]]:
    """For each segment: how many equal ones stand in a row, and is it the best of them?

    The best one is the likeliest to be real: the most certain, then the
    shortest (ghosts fill a whole window), then the first.
    """
    keys = [tuple(t.text for t in tokenize(_text(s))) for s in segments]
    out: list[tuple[int, bool]] = []
    start = 0
    while start < len(keys):
        stop = start + 1
        while stop < len(keys) and keys[start] and keys[stop] == keys[start]:
            stop += 1
        best = min(
            range(start, stop),
            key=lambda i: (-(_first_probability(segments[i]) or 0), _length(segments[i]) or 0, i),
        )
        out.extend((stop - start, i == best) for i in range(start, stop))
        start = stop
    return out


def _examine(
    segment: Any, run: int, best: bool, aggressive: bool, echo: bool = False
) -> tuple[str | None, list[tuple]]:
    """What is left of one segment (``None``: nothing), and notes on what was wrong."""
    text, notes = _text(segment), []
    if _is_empty(text):
        return None, [(EMPTY, "punctuation only", None)]

    text, credit = _cut_credits(text)
    if credit is not None:
        if not tokenize(text):
            return None, [(CREDIT, "subtitle credit", None)]
        notes.append((CREDIT, "subtitle credit", text.strip()))

    pieces = cover([t.text for t in tokenize(text)])
    if pieces:
        kind = FILLER if any(p.kind == FILLER for p in pieces) else OUTRO
        reason = _evidence(segment, run, best, kind, echo)
        if reason is None and aggressive and kind == OUTRO:
            reason = "video outro (aggressive)"
        if reason is not None:
            return None, [*notes, (kind, reason, None)]

    if run >= LOOP_SEGMENTS and not best:
        return None, [*notes, (LOOP, f"same line {run} times in a row", None)]
    text, repeats = _collapse_loop(text)
    if repeats > 1:
        notes.append((LOOP, f"repeated {repeats} times inside one line", text.strip()))
    return text, notes


def clean(segments: Iterable[Any], *, aggressive: bool = False) -> Result:
    """Remove what Whisper made up.

    ``segments`` may be dicts or objects with ``text`` and, if known, ``start``
    and ``end`` in seconds: the output of openai-whisper or faster-whisper
    works as is, and so do plain strings. Segments that are kept unchanged
    come back as the very same objects.

    ``aggressive`` also removes outros ("Thanks for watching!") that have no
    evidence against them. Use it for calls and dictation, not for videos.
    """
    items = list(segments)
    result = Result()
    keys = [tuple(t.text for t in tokenize(_text(s))) for s in items]
    removed: set[int] = set()
    for index, (segment, (run, best)) in enumerate(zip(items, _runs(items))):
        original = _text(segment)
        echo = index > 0 and index - 1 in removed and bool(keys[index]) and keys[index] == keys[index - 1]
        text, notes = _examine(segment, run, best, aggressive, echo)
        if text is None:
            removed.add(index)
        start, end = _get(segment, "start"), _get(segment, "end")
        for kind, reason, kept in notes:
            result.findings.append(Finding(index, original.strip(), kind, reason, start, end, kept))
        if text is not None:
            result.segments.append(segment if text == original else _with_text(segment, text))
    return result


def clean_text(text: str, *, aggressive: bool = False) -> str:
    """:func:`clean` for a bare string, line by line.

    Without timings or probabilities only credits, loops and repeated phrases
    can be recognised; pass ``aggressive=True`` to drop outros as well.
    """
    return "\n".join(clean(text.split("\n"), aggressive=aggressive).segments)
