"""The phrase lists and how text is matched against them.

Lists live in ``data/<lang>.txt`` so that adding a phrase needs no Python. All
languages are always searched: Whisper happily answers Russian silence in
English, so the language of the recording is not a useful filter.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from functools import cache
from importlib import resources
from typing import NamedTuple

#: Kinds of phrase, from "nobody ever says this" to "people say this all day".
CREDIT, OUTRO, FILLER = "credit", "outro", "filler"
KINDS = (CREDIT, OUTRO, FILLER)

#: ``*`` in a phrase stands for this many words: a name, a studio, a site.
WILDCARD_MAX = 5

# Scripts written without spaces: one character is one token there.
_UNSPACED = "฀-๿぀-ヿ㐀-䶿一-鿿ｦ-ﾟ"
_TOKEN = re.compile(rf"\*|[{_UNSPACED}]|(?:(?![{_UNSPACED}])[^\W_])+(?:[̀-ͯ])*")


class Token(NamedTuple):
    text: str
    start: int
    end: int


class Phrase(NamedTuple):
    words: tuple[str, ...]
    kind: str
    lang: str
    text: str
    source: str


def fold(word: str) -> str:
    """Case, width and the Russian ё/е choice carry no meaning here."""
    return unicodedata.normalize("NFKC", word).casefold().replace("ё", "е")


def tokenize(text: str) -> list[Token]:
    return [Token(fold(m.group()), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def parse(source: str, lang: str) -> Iterator[Phrase]:
    kind = None
    for number, raw in enumerate(source.splitlines(), 1):
        line, _, origin = raw.partition("  #")
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            kind = line.strip("[]")
            if kind not in KINDS:
                raise ValueError(f"{lang}.txt:{number}: unknown section {line}")
            continue
        if kind is None:
            raise ValueError(f"{lang}.txt:{number}: phrase before the first [section]")
        words = tuple(t.text for t in tokenize(line))
        yield Phrase(words, kind, lang, line, origin.strip())


@cache
def load() -> tuple[Phrase, ...]:
    found = []
    folder = resources.files(__package__) / "data"
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".txt"):
            found.extend(parse(entry.read_text(encoding="utf-8"), entry.name[:-4]))
    return tuple(found)


@cache
def _index() -> dict[str, tuple[Phrase, ...]]:
    index: dict[str, list[Phrase]] = {}
    for phrase in load():
        index.setdefault(phrase.words[0], []).append(phrase)
    # Longest first, so "thank you for watching" wins over "thank you".
    return {k: tuple(sorted(v, key=lambda p: -len(p.words))) for k, v in index.items()}


def _ends(pattern: tuple[str, ...], words: list[str], at: int) -> Iterator[int]:
    """Every position where ``pattern`` can stop matching ``words`` from ``at``."""
    if not pattern:
        yield at
    elif pattern[0] == "*":
        for size in range(1, WILDCARD_MAX + 1):
            if at + size > len(words):
                return
            yield from _ends(pattern[1:], words, at + size)
    elif at < len(words) and words[at] == pattern[0]:
        yield from _ends(pattern[1:], words, at + 1)


def matches_at(words: list[str], at: int) -> Iterator[tuple[Phrase, int]]:
    """Phrases starting at word ``at``, with the position each one ends at."""
    if at < len(words):
        for phrase in _index().get(words[at], ()):
            for end in _ends(phrase.words, words, at):
                yield phrase, end


def cover(words: list[str]) -> list[Phrase] | None:
    """Split ``words`` into known phrases with nothing left over, or give up."""
    if not words:
        return None
    dead: set[int] = set()

    def walk(at: int) -> list[Phrase] | None:
        if at == len(words):
            return []
        if at in dead:
            return None
        for phrase, end in matches_at(words, at):
            rest = walk(end)
            if rest is not None:
                return [phrase, *rest]
        dead.add(at)
        return None

    return walk(0)
