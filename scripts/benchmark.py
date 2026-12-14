#!/usr/bin/env python3
"""Measure both kinds of mistake: ghosts missed and real words deleted.

Ghosts: whatever whisper.cpp writes for speech-free audio. The seeds start at
2000, so this is not the audio the phrase lists were collected from.
Real words: short everyday phrases spoken by macOS `say`, placed between
stretches of noise, which is where they look most like ghosts.

    python scripts/benchmark.py --model ggml-large-v3-turbo.bin

macOS only (needs `say` and `afconvert`), plus `whisper-cli` on PATH.
"""

from __future__ import annotations

import argparse
import array
import json
import random
import subprocess
import sys
import tempfile
import wave
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import harvest  # noqa: E402

from whisper_ghosts.formats import clean_document  # noqa: E402
from whisper_ghosts.phrases import tokenize  # noqa: E402

# Only phrases that are on the lists: anything else is never at risk.
SPOKEN = {
    "en": (
        "Karen",
        ["Thank you.", "Okay.", "I'm sorry.", "Bye.", "Thanks for watching!", "See you in the next video."],
    ),
    "ru": ("Milena", ["Спасибо.", "Продолжение следует.", "Спасибо за просмотр!", "Подписывайтесь на канал."]),
    "de": ("Anna", ["Vielen Dank.", "Amen.", "Vielen Dank fürs Zuschauen!", "So, jetzt geht's."]),
    "fr": ("Amélie", ["Merci.", "Merci d'avoir regardé cette vidéo."]),
    "es": ("Paulina", ["Gracias.", "Gracias por ver el video.", "Suscríbete al canal."]),
}
PAUSES = ((1, 2), (5, 3), (18, 9), (38, 12), (47, 20))  # seconds of noise before and after
NOISE = (0.005, 0.03)


def plain(text: str) -> str:
    return " ".join(t.text for t in tokenize(text))


def write(path: Path, samples) -> None:
    data = array.array("h", (int(max(-1.0, min(1.0, x)) * 32767) for x in samples))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(harvest.RATE)
        f.writeframes(data.tobytes())


def speak(folder: Path, voice: str, text: str) -> list[float]:
    raw, wav = folder / "say.aiff", folder / "say-tmp.wav"
    subprocess.run(["say", "-v", voice, "-o", str(raw), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", f"LEI16@{harvest.RATE}", "-c", "1", str(raw), str(wav)], check=True
    )
    with wave.open(str(wav)) as f:
        return [x / 32768 for x in array.array("h", f.readframes(f.getnframes()))]


def transcribe(binary: str, model: str, lang: str, clips: list[Path]) -> dict[str, dict]:
    subprocess.run(
        [binary, "-m", model, "-l", lang, "-ojf", "-np", *map(str, clips)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {c.stem: json.loads(Path(f"{c}.json").read_text("utf-8", "replace")) for c in clips}


def bare(report: dict) -> dict:
    """The same transcript as a subtitle file would carry it: no probabilities."""
    rows = [{k: v for k, v in s.items() if k != "tokens"} for s in report["transcription"]]
    return {"transcription": rows}


def lines(report: dict) -> list[str]:
    return [s["text"].strip() for s in report["transcription"] if s["text"].strip()]


def removed(report: dict) -> list:
    _, result = clean_document(json.dumps(report), "json")
    return [f for f in result.findings if f.kept is None]


def heard(item: dict) -> int | None:
    """Which line holds the spoken phrase. A ghost with the same words may stand next to it."""
    want = plain(item["phrase"])
    for index, line in enumerate(item["report"]["transcription"]):
        inside = line["offsets"]["from"] <= item["at"] * 1000 <= line["offsets"]["to"]
        if inside and want in plain(line["text"]):
            return index
    return None


def collect(binary: str, model: str, lang: str, seeds: int) -> dict:
    voice, phrases = SPOKEN[lang]
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        silent = harvest.synthesise(folder, seeds, first_seed=2000)
        spoken = {}
        for i, phrase in enumerate(phrases):
            speech = speak(folder, voice, phrase)
            for j, ((before, after), level) in enumerate(product(PAUSES, NOISE)):
                noise = harvest.brown(rng, harvest.RATE * (before + after), level)
                cut = harvest.RATE * before
                path = folder / f"spoken-{i}-{j}.wav"
                write(path, noise[:cut] + speech + noise[cut:])
                spoken[path] = {"phrase": phrase, "at": before + len(speech) / harvest.RATE / 2}
        ghosts = transcribe(binary, model, lang, silent)
        real = transcribe(binary, model, lang, list(spoken))
    return {
        "ghosts": list(ghosts.values()),
        "real": [{**item, "report": real[path.stem]} for path, item in spoken.items()],
    }


def score(data: dict) -> list[int]:
    row = [0] * 6
    for report in data["ghosts"]:
        row[0] += len(lines(report))
        row[1] += len(removed(report))
        row[2] += len(removed(bare(report)))
    for item in data["real"]:
        index = heard(item)
        if index is not None:
            row[3] += 1
            row[4] += any(f.index == index for f in removed(item["report"]))
            row[5] += any(f.index == index for f in removed(bare(item["report"])))
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="path to a ggml Whisper model")
    source.add_argument("--load", type=Path, help="score reports saved earlier with --save")
    parser.add_argument("--binary", default="whisper-cli")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--save", type=Path, help="keep the raw Whisper reports here")
    args = parser.parse_args()

    saved = json.loads(args.load.read_text("utf-8")) if args.load else {}
    print("lang   ghosts  caught  (timings only)     real  deleted  (timings only)")
    total = [0] * 6
    for lang in saved or SPOKEN:
        if args.model:
            saved[lang] = collect(args.binary, args.model, lang, args.seeds)
        row = score(saved[lang])
        total = [a + b for a, b in zip(total, row)]
        print("{:4}{:9}{:8}{:16}{:9}{:9}{:16}".format(lang, *row), flush=True)
    print("{:4}{:9}{:8}{:16}{:9}{:9}{:16}".format("all", *total))
    if args.save:
        args.save.write_text(json.dumps(saved, ensure_ascii=False), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
