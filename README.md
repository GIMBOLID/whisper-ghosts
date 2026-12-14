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

## Evidence

A filter that deletes every "Thank you" is easy to write and bad to use: people
say thank you. So phrases come in three kinds.

| Kind     | Example                                | Removed                                |
|----------|----------------------------------------|----------------------------------------|
| `credit` | Subtitles by the Amara.org community   | on sight: nobody says it aloud         |
| `outro`  | Thanks for watching!                   | with evidence, or with `--aggressive`  |
| `filler` | Thank you.                             | only with evidence                     |

Evidence is any one of these:

- **The model was guessing.** The first word has a probability below 0.35. This
  is the strongest signal, and the reason to keep probabilities in your output
  (see below). It works the other way too: from 0.8 up, the model is believed
  and the rest of this list is ignored.
- **The model heard no speech:** `no_speech_prob` of 0.6 or more.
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

Measured with whisper.cpp and large-v3-turbo (q8_0) in English, Russian, German,
French and Spanish. The thresholds were chosen on other recordings, with other
noise, pauses and, where possible, voices.

|                                     | With probabilities | Timings only (SRT, VTT) |
|-------------------------------------|-------------------:|------------------------:|
| Invented lines removed              |    232 of 277, 84% |         166 of 277, 60% |
| Real phrases deleted by mistake     |       6 of 139, 4% |            6 of 139, 4% |

The second row is a stress test, not an average call. Every phrase in it is on
the lists, spoken by a synthetic voice, alone, in the middle of noise. All the
mistakes came after 18 seconds or more without speech; after pauses of up
to 5 seconds there were none in 64 phrases. If such a phrase matters to you, read the report: everything
removed is listed with the reason.

faster-whisper and openai-whisper have not been measured. Their output is read, but
they average the probability over a whole word, so the signal may be weaker.

To repeat this on a Mac: `python scripts/benchmark.py --model <ggml model>`.

## What it does not do

- It only knows phrases on its lists, plus loops. Whisper can also invent a
  plausible new sentence, and that will get through.
- It leaves descriptions of sound alone: `* Musik *`, `[Music]`.
- It does not look at the audio. Cutting silence *before* transcription (VAD)
  prevents more ghosts than any filter removes afterwards. Use both.
- If a loop is cut inside a line, the `words` of that segment are left as they were.

## Add your language

Whisper has different ghosts in every language. If you met one that is not here,
it is a one-line change to a text file: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

Many English phrases come from the list published with *Investigation of Whisper
ASR Hallucinations Induced by Non-Speech Audio*
([arXiv:2501.11378](https://arxiv.org/abs/2501.11378)) by the AGH Signal
Processing Group, MIT licence: see [THIRD_PARTY.md](THIRD_PARTY.md).

MIT licence. Not affiliated with OpenAI.
