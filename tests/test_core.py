"""What goes, and above all what stays."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import dataclass

import pytest

from whisper_ghosts import clean, clean_text


def seg(text, start=0.0, end=2.0, **extra):
    return {"text": text, "start": start, "end": end, **extra}


def texts(segments, **options):
    return [s["text"] for s in clean(segments, **options).segments]


# --- credits: nobody says these aloud ------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "Subtitles by the Amara.org community",
        " subtitles by the amara.org community.",
        "Субтитры сделал DimaTorzok",
        "Редактор субтитров А.Семкин Корректор А.Егорова",
        "Untertitelung des ZDF, 2020",
        "Untertitelung des ZDF für funk, 2017",
        "Sous-titrage ST' 501",
    ],
)
def test_credit_goes_on_sight(line):
    result = clean([seg("Let's begin."), seg(line)])
    assert [s["text"] for s in result.segments] == ["Let's begin."]
    assert [f.kind for f in result.findings] == ["credit"]


def test_credit_is_cut_from_the_end_of_real_speech():
    result = clean([seg(" До встречи в четверг. Субтитры сделал DimaTorzok")])
    assert result.segments == [seg(" До встречи в четверг.")]
    assert result.findings[0].kept == "До встречи в четверг."


def test_credit_is_cut_from_the_start_of_real_speech():
    assert texts([seg("Субтитры сделал DimaTorzok. Итак, начнём.")]) == ["Итак, начнём."]


@pytest.mark.parametrize(
    "line",
    [
        "Whisper keeps writing subtitles by the Amara.org community for me",
        "It printed Субтитры сделал DimaTorzok again and I gave up.",
        "Subtitles by default are switched off.",
        "The transcription by Anna was better.",
    ],
)
def test_talking_about_credits_is_not_a_credit(line):
    assert texts([seg(line)]) == [line]


# --- everyday words need evidence ------------------------------------------------


@pytest.mark.parametrize("line", ["Thank you.", "Спасибо.", "So", "Thanks for watching!", "Продолжение следует..."])
def test_everyday_words_stay_without_evidence(line):
    assert texts([seg("How is it going?"), seg(line)]) == ["How is it going?", line]


def test_real_thanks_after_a_long_pause_stays():
    # A real measurement: whisper.cpp gave a spoken "Спасибо." 15.7 seconds.
    real = seg("Спасибо.", 30.0, 45.72, tokens=[{"text": "[_BEG_]", "p": 0.1}, {"text": " Спасибо", "p": 0.84}])
    assert clean([real]).findings == []


@pytest.mark.parametrize(
    "evidence",
    [
        {"no_speech_prob": 0.91},
        {"words": [{"word": " Thank", "probability": 0.15}, {"word": " you.", "probability": 1.0}]},
        {"tokens": [{"text": "[_BEG_]", "p": 0.9}, {"text": " Thank", "p": 0.15}, {"text": " you", "p": 1.0}]},
        {"start": 60.0, "end": 89.4},
    ],
)
def test_everyday_words_go_with_evidence(evidence):
    assert texts([{**seg(" Thank you."), **evidence}]) == []


def test_evidence_does_not_touch_unknown_text():
    line = seg("The invoice is overdue.", 0, 29, no_speech_prob=0.99, words=[{"probability": 0.01}])
    assert clean([line]).segments == [line]


def test_openai_token_ids_are_not_probabilities():
    assert texts([seg("Thank you.", tokens=[50364, 1044, 291, 13])]) == ["Thank you."]


def test_whisperx_alignment_score_is_not_a_probability():
    assert texts([seg("Thank you.", words=[{"word": "Thank", "score": 0.1}])]) == ["Thank you."]


def test_a_confident_first_word_outweighs_timing_and_repetition():
    # All three are real measurements: two ghosts, then a person who means it.
    words = [{"word": " Thank", "probability": 0.97}]
    sure = seg(" Thank you.", 60.0, 89.0, words=words, no_speech_prob=0.7)
    assert texts([seg(" Thank you.", 0, 30), seg(" Thank you.", 30, 60), sure]) == [" Thank you."]
    assert clean([sure]).segments == [sure]


def test_outro_echoing_a_removed_ghost_goes_despite_confidence():
    # Real calls: the first "Продолжение следует..." is a guess (0.24); the model then repeats
    # its own text with 0.99. People do not say this on a call twice in a row.
    guess = [{"word": " Продолжение", "probability": 0.24}]
    sure = [{"word": " Продолжение", "probability": 0.99}]
    lines = [seg("Продолжение следует...", 0, 30, words=guess), seg("Продолжение следует...", 30, 49, words=sure)]
    assert texts(lines) == []


def test_an_echo_needs_the_ghost_before_it_removed():
    sure = [{"word": " Продолжение", "probability": 0.99}]
    line = seg("Продолжение следует...", 30, 49, words=sure)
    assert texts([seg("Итак, план такой."), line]) == ["Итак, план такой.", "Продолжение следует..."]


def test_stock_phrase_three_times_running_keeps_the_most_credible():
    run = [seg("Thank you.", 0, 12), seg("Thank you.", 12, 13), seg("thank you", 13, 24)]
    assert clean([seg("Hi."), *run]).segments == [seg("Hi."), run[1]]
    assert len(texts(run[:2])) == 2


def test_a_person_may_say_thanks_three_times():
    assert texts([seg("Thank you, thank you, thank you!")]) == ["Thank you, thank you, thank you!"]


def test_aggressive_drops_outros_but_not_thanks():
    lines = [seg("Thanks for watching!"), seg("Thank you.")]
    assert texts(lines, aggressive=True) == ["Thank you."]


# --- loops ----------------------------------------------------------------------


def test_repeated_segments_collapse_to_one():
    result = clean([seg("We need to go there.", i, i + 1) for i in range(6)])
    assert len(result.segments) == 1
    assert {f.kind for f in result.findings} == {"loop"}


def test_loop_inside_a_line():
    assert texts([seg("And then I" + " you" * 40)]) == ["And then I you"]
    assert texts([seg("ですから" + "そうですね" * 9)]) == ["ですからそうですね"]


@pytest.mark.parametrize("line", ["No, no, no, no, no!", "Да-да-да-да.", "1,000,000,000", "ha ha ha ha ha"])
def test_human_repetition_stays(line):
    assert texts([seg(line)]) == [line]


# --- shapes of input ---------------------------------------------------------------


def test_punctuation_only_goes():
    assert texts([seg(" ."), seg("..."), seg("♪♪"), seg("")]) == ["♪♪", ""]


def test_kept_segments_are_the_same_objects():
    line = seg("Hello there.")
    assert clean([line]).segments[0] is line


@dataclass(frozen=True)
class Frozen:
    text: str
    start: float
    end: float
    no_speech_prob: float = 0.0


Tuple = namedtuple("Tuple", "text start end")


@pytest.mark.parametrize("make", [Frozen, Tuple])
def test_objects_work_like_dicts(make):
    result = clean([make("Bye then. Субтитры сделал DimaTorzok", 0, 2), make("Субтитры сделал DimaTorzok", 2, 4)])
    assert result.segments == [make("Bye then.", 0, 2)]


def test_generator_input():
    assert len(clean(s for s in [seg("One."), seg("Two.")]).segments) == 2


def test_clean_text():
    assert clean_text("Hello.\n\nСубтитры сделал DimaTorzok\nThank you.") == "Hello.\n\nThank you."
    assert clean_text("") == ""
