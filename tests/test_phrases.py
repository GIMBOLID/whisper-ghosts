"""The lists are the part people edit most, so they get their own checks."""

from __future__ import annotations

import pytest

from whisper_ghosts.phrases import cover, load, parse, tokenize


def test_every_phrase_says_where_it_came_from():
    assert [f"{p.lang}: {p.text}" for p in load() if not p.source] == []


def test_no_duplicates():
    seen, twice = {}, []
    for phrase in load():
        if phrase.words in seen:
            twice.append(f"{phrase.lang}: {phrase.text} (also in {seen[phrase.words]})")
        seen[phrase.words] = phrase.lang
    assert twice == []


def test_every_phrase_matches_itself():
    for phrase in load():
        words = [t.text for t in tokenize(phrase.text.replace("*", "Somebody"))]
        assert cover(words), phrase


def test_credits_are_long_enough_to_be_safe():
    # A credit is removed on sight, so one or two common words must never be one.
    for phrase in load():
        if phrase.kind == "credit":
            assert len(phrase.text) >= 8 or len(phrase.words) >= 5, phrase  # Chinese says more per character
            assert phrase.words[0] != "*" and phrase.words != ("*",), phrase


def test_list_syntax():
    good = list(parse("# note\n[outro]\nThe end  # issue 1\n", "xx"))
    assert (good[0].text, good[0].source, good[0].kind) == ("The end", "issue 1", "outro")
    with pytest.raises(ValueError, match="xx.txt:1"):
        list(parse("The end\n", "xx"))
    with pytest.raises(ValueError, match="unknown section"):
        list(parse("[nonsense]\n", "xx"))
