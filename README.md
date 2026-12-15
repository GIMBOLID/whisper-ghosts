# whisper-ghosts

**Remove the phrases Whisper invents when nobody is talking.**

Give Whisper silence and it will not return silence. It returns the subtitles it
was trained on. This is what large-v3-turbo wrote most often for 78 clips of
silence, noise and tones, with not a word spoken in any of them:

| Language | Most frequent line             | Times |
|----------|--------------------------------|------:|
| Arabic   | ترجمة نانسي قنقر               |    73 |
| Turkish  | Altyazı M.K.                   |    62 |
| Japanese | ご視聴ありがとうございました   |    52 |
| Russian  | Продолжение следует...         |    49 |
| English  | Thank you.                     |    37 |
| French   | Sous-titrage ST' 501           |    34 |
| German   | Untertitelung des ZDF, 2020    |    22 |

`whisper-ghosts` takes such lines out of a finished transcript. It is a list of
phrases in 16 languages plus rules for telling an invented "Thank you" from a
real one. Pure Python, no dependencies, no model to download.

It is the first step of a larger aim: speech recognition for meetings that runs
on the user's own device and does not make things up. See [Where this is going](#where-this-is-going).

## Install

```bash
pip install git+https://github.com/GIMBOLID/whisper-ghosts
```

Python 3.9 or newer. Not on PyPI yet.

## Use

On a file (`.srt`, `.vtt`, `.txt`, or the JSON of openai-whisper or whisper.cpp):

```console
$ whisper-ghosts clean call.srt -o call.clean.srt
  drop  0:01:00  Субтитры создавал DimaTorzok  (subtitle credit)
  drop  0:01:30  Редактор субтитров А.Семкин Корректор А.Егорова  (subtitle credit)
2 found in call.srt
```

`--dry-run` only reports, and exits with 1 if anything was found. `--in-place`
overwrites the file. Cues that are kept are renumbered and otherwise untouched.

In Python:

```python
from whisper_ghosts import clean

result = clean(whisper_output["segments"])  # dicts or objects with .text
result.segments  # what is left
result.findings  # what was removed, and why
```

For a bare string, such as a dictation result, there is `clean_text(text)`.

## Before you filter: two settings

A filter cleans up after the fact. Two settings prevent much of the damage:

- **Do not feed Whisper its own previous text.** Once it has written
  "Продолжение следует...", it reads that back and keeps going, sometimes over
  real speech. On 39 real call tracks (27 min of speech), turning this off cut
  speech hidden under invented lines from 71 s to 14 s, and lines on silence
  that remain after this filter from 44 to 16.

  | Tool           | Setting                                                   |
  |----------------|-----------------------------------------------------------|
  | whisper.cpp    | `whisper-cli -mc 0`                                       |
  | faster-whisper | `model.transcribe(..., condition_on_previous_text=False)` |
  | openai-whisper | `whisper --condition_on_previous_text False`              |

- **Cut silence out before transcribing** (voice activity detection). Nothing
  to hear, nothing to invent.

## Evidence

A filter that deletes every "Thank you" is easy to write and bad to use: people
say thank you. So phrases come in three kinds.

| Kind     | Example                                | Removed                                |
|----------|----------------------------------------|----------------------------------------|
| `credit` | Subtitles by the Amara.org community   | on sight: nobody says it aloud         |
| `outro`  | Thanks for watching!                   | with evidence, or with `--aggressive`  |
| `filler` | Thank you.                             | only with evidence                     |

Evidence is any one of these:

- **The model was guessing.** The first word has a probability below 0.35. It
  works the other way too: from 0.8 up, the model is believed and the timing
  rules below are ignored.
- **An outro repeats a ghost just removed.** Whisper reads its own text back, so
  the second "Продолжение следует..." comes with 0.95-0.99 confidence. For
  outros, which people rarely say on a call, confidence is no alibi here.
- **The model heard no speech:** `no_speech_prob` of 0.6 or more. Note:
  large-v3-turbo reports almost exactly 0 even on pure silence, so with that
  model this signal never fires.
- **A few words fill a whole window:** 25 seconds or longer.
- **The same phrase three times running.** The most credible copy stays.

Duration alone is a trap. In one test call a person really did say "Спасибо."
after a long pause, and whisper.cpp stretched it over 15.7 seconds. It looked
just like a ghost. Its first word had a probability of 0.84, though, while the
ghosts in the same call had 0.14 and 0.07.

Loops ("you you you you…", or one line repeated five times) are cut down to a
single copy, whatever the text.

### Give it probabilities

| Tool           | How                                              |
|----------------|--------------------------------------------------|
| whisper.cpp    | `whisper-cli -ojf`                               |
| faster-whisper | `model.transcribe(..., word_timestamps=True)`    |
| openai-whisper | `whisper --word_timestamps True -f json`         |

Subtitle files carry only timings, so fewer ghosts can be caught there safely.

## How well it works

### On real calls

49 tracks of real Russian calls, 9.8 hours, transcribed with whisper.cpp
defaults (large-v3-turbo q8_0, no silence cutting). Silence was judged by a
separate speech detector (Silero VAD), not by the phrase lists. None of these
calls were used to write the rules. The recordings are private: only these
counts are published.

|                                                      |              |
|------------------------------------------------------|-------------:|
| Lines with no voice under them                       |        1 424 |
| Removed                                              |  1 291 (91%) |
| Known phrases left on silence                        |            5 |
| Everyday phrases removed while a voice was present   |          193 |

Most of those 193 are lines Whisper wrote *instead of* what was said. Each was
cut out and transcribed again on its own: in 170 someone said something else.
In the other 23 the model wrote "Продолжение следует..." again; no ordinary
word, such as "Спасибо", was confirmed. What the voice actually said there is
lost either way: removing the line does not bring it back. That is what the
settings above are for.

### On synthetic tests

Measured with whisper.cpp and large-v3-turbo (q8_0) in English, Russian, German,
French and Spanish, on noise and on short phrases spoken by macOS voices.

|                                     | With probabilities | Timings only (SRT, VTT) |
|-------------------------------------|-------------------:|------------------------:|
| Invented lines removed              |    184 of 227, 81% |         129 of 227, 57% |
| Real phrases deleted by mistake     |       6 of 139, 4% |            6 of 139, 4% |

The phrase lists were collected from the same model, which flatters the first
row; 10 clips that repeated earlier ones are left out. The second row is a
stress test: every phrase is on the lists, alone, in the middle of noise. All
six mistakes came after 18 seconds or more without speech. 51 of the 190 spoken
phrases were not transcribed at all and are not counted.

To repeat this on a Mac: `python scripts/benchmark.py --model <ggml model>`.

## What it does not do

- It only knows phrases on its lists, plus loops. Whisper can also invent a
  plausible new sentence, and that will get through.
- It leaves descriptions of sound alone: `* Musik *`, `[Music]`.
- It does not look at the audio, and it cannot bring back speech that Whisper
  replaced with a ghost. Use the two settings above as well.
- If a loop is cut inside a line, the `words` of that segment are left as they were.

## Where this is going

The end goal is speech recognition for meetings and other workplace audio that
runs locally, on the user's own device, even a modest one, and that gets the
common words and phrases of everyday work right in many languages, without
inventing text.

There are two ways to get there: correct Whisper itself, or build a smaller
model of our own that is designed for this from the start. This repository
starts with the filter because it is useful today. Experiments inside the model
have already removed nearly all invented lines on unseen calls: see
[research/](research/README.md). The plan is in [ROADMAP.md](ROADMAP.md).

## Add your language

Whisper has different ghosts in every language. If you met one that is not here,
it is a one-line change to a text file: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

Many English phrases come from the list published with *Investigation of Whisper
ASR Hallucinations Induced by Non-Speech Audio*
([arXiv:2501.11378](https://arxiv.org/abs/2501.11378)) by the AGH Signal
Processing Group, MIT licence: see [THIRD_PARTY.md](THIRD_PARTY.md).

MIT licence. Not affiliated with OpenAI.
