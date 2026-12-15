# Contributing

The most useful thing you can send is a phrase Whisper invented for you. No
Python needed: the lists are plain text in `src/whisper_ghosts/data/`.

## Adding a phrase

Open `<language code>.txt`, or create it, and add a line under the right heading:

```
[credit]
Untertitelung des ZDF, 2020  # harvest: large-v3-turbo

[outro]
Thanks for watching  # issue 12

[filler]
Thank you  # harvest: large-v3-turbo
```

| Heading    | What belongs there                                        | When it is removed              |
|------------|-----------------------------------------------------------|---------------------------------|
| `[credit]` | Subtitle credits. Nobody says these aloud in a recording. | On sight                        |
| `[outro]`  | Video sign-offs: people say them, but rarely on a call.   | With evidence, or `--aggressive` |
| `[filler]` | Ordinary words: "thank you", "okay", "so".                | Only with evidence              |

If in doubt, pick the lower row. Deleting something a person really said is the
worse mistake.

- Two spaces and `#` start the note on where the phrase came from. It is
  required: an issue link, `harvest: <model>`, or a paper. `AGH` is the paper in
  [THIRD_PARTY.md](THIRD_PARTY.md); `GitHub` means a code search found the phrase
  next to the word "hallucination" in other projects. `seen in real calls` means it
  was found in real recordings that are not published.
- Case, punctuation and е/ё do not matter.
- `*` stands for one to five words (in Chinese or Japanese, characters), for
  credits that carry a changing name.

## Finding phrases for your language

`scripts/harvest.py` feeds Whisper silence and noise and prints what it makes up:

```bash
python scripts/harvest.py --model ggml-large-v3-turbo.bin --lang sv
```

It needs `whisper-cli` from [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
and nothing else.

## Changing the rules

```bash
uv run pytest
uv run ruff check .
```

A change to thresholds in `core.py` should come with the output of
`scripts/benchmark.py` before and after. The "deleted" column matters more than
the "caught" one.
