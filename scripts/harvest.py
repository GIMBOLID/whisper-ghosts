#!/usr/bin/env python3
"""Find out what Whisper invents when nobody is talking.

Synthesises speech-free audio (silence, noise, hum, tones, clicks), runs it
through whisper.cpp with each language forced, and counts what comes back.
Every line it prints is a hallucination by construction: there is no speech in
the input.

    python scripts/harvest.py --model ggml-large-v3-turbo.bin --lang en,ru,de

Needs `whisper-cli` (whisper.cpp) on PATH. Standard library only.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import random
import subprocess
import sys
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path

RATE = 16000


def white(rng, n, amp):
    return [rng.uniform(-amp, amp) for _ in range(n)]


def brown(rng, n, amp):
    out, level = [], 0.0
    for _ in range(n):
        level = 0.995 * level + rng.uniform(-1, 1) * 0.1
        out.append(level)
    peak = max(map(abs, out)) or 1.0
    return [x / peak * amp for x in out]


def pink(rng, n, amp):
    # Paul Kellet's economy filter.
    b0 = b1 = b2 = 0.0
    out = []
    for _ in range(n):
        w = rng.uniform(-1, 1)
        b0 = 0.99765 * b0 + w * 0.0990460
        b1 = 0.96300 * b1 + w * 0.2965164
        b2 = 0.57000 * b2 + w * 1.0526913
        out.append(b0 + b1 + b2 + w * 0.1848)
    peak = max(map(abs, out)) or 1.0
    return [x / peak * amp for x in out]


def tone(n, freqs, amp):
    return [amp / len(freqs) * sum(math.sin(2 * math.pi * f * i / RATE) for f in freqs) for i in range(n)]


def gated(samples, period, duty):
    """Switch a signal on and off: beeps, clicks, something like breathing."""
    return [x if (i / RATE) % period < duty else 0.0 for i, x in enumerate(samples)]


def synthesise(folder: Path, seeds: int, first_seed: int = 0) -> list[Path]:
    clips = {}
    for seconds in (3, 8, 15, 30):
        clips[f"silence-{seconds}s"] = [0.0] * (RATE * seconds)
    for seed in range(first_seed, first_seed + seeds):
        rng = random.Random(seed)
        for make in (white, pink, brown):
            for amp in (0.003, 0.03, 0.3):
                seconds = rng.choice((4, 9, 20, 30))
                clips[f"{make.__name__}-{amp}-{seed}"] = make(rng, RATE * seconds, amp)
        clips[f"breath-{seed}"] = gated(pink(rng, RATE * 12, 0.05), 3.1, 1.2)
        clips[f"clicks-{seed}"] = gated(white(rng, RATE * 10, 0.4), rng.uniform(0.4, 1.6), 0.02)
        root = rng.choice((196, 220, 262, 330))
        clips[f"chord-{seed}"] = gated(tone(RATE * 14, (root, root * 1.25, root * 1.5), 0.4), 2.0, 1.7)
    clips["hum-50hz"] = tone(RATE * 10, (50, 100, 150), 0.2)
    clips["beeps"] = gated(tone(RATE * 12, (800,), 0.3), 1.0, 0.2)

    paths = []
    for name, samples in clips.items():
        path = folder / f"{name}.wav"
        data = array.array("h", (int(max(-1.0, min(1.0, x)) * 32767) for x in samples))
        if sys.byteorder == "big":
            data.byteswap()
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(data.tobytes())
        paths.append(path)
    return paths


def transcribe(binary: str, model: str, lang: str, clips: list[Path]) -> dict[str, list[str]]:
    subprocess.run(
        [binary, "-m", model, "-l", lang, "-oj", "-np", *map(str, clips)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    result = {}
    for clip in clips:
        report = Path(f"{clip}.json")
        data = json.loads(report.read_text(encoding="utf-8", errors="replace"))
        result[clip.stem] = [s["text"].strip() for s in data["transcription"] if s["text"].strip()]
        report.unlink()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="path to a ggml Whisper model")
    parser.add_argument("--lang", default="en", help="comma-separated language codes")
    parser.add_argument("--seeds", type=int, default=2, help="noise variations per kind")
    parser.add_argument("--binary", default="whisper-cli")
    parser.add_argument("--out", type=Path, help="write the raw report here as JSON")
    args = parser.parse_args()

    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        clips = synthesise(Path(tmp), args.seeds)
        for lang in args.lang.split(","):
            counts, where = Counter(), defaultdict(set)
            for clip, lines in transcribe(args.binary, args.model, lang, clips).items():
                for line in lines:
                    counts[line] += 1
                    where[line].add(clip.split("-")[0])
            report[lang] = [{"text": t, "count": c, "audio": sorted(where[t])} for t, c in counts.most_common()]
            print(f"\n[{lang}] {len(clips)} speech-free clips")
            for row in report[lang][:25]:
                print(f"  {row['count']:>4}  {row['text']}   ({', '.join(row['audio'])})")
            sys.stdout.flush()
    if args.out:
        args.out.write_text(
            json.dumps({"model": Path(args.model).name, "languages": report}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
