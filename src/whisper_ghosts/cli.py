"""Command line: ``whisper-ghosts clean talk.srt -o talk.clean.srt``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .core import Finding
from .formats import FORMATS, clean_document, detect


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02}:{rest:02}  "


def _describe(finding: Finding) -> str:
    verb = "cut " if finding.kept is not None else "drop"
    text = finding.text.replace("\n", " / ")
    if len(text) > 70:
        text = text[:67] + "..."
    return f"  {verb}  {_clock(finding.start)}{text}  ({finding.reason})"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisper-ghosts", description="Remove the phrases Whisper invents when nobody is talking."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("clean", help="clean a transcript (srt, vtt, json, txt)")
    cmd.add_argument("file", help="transcript to clean, or - for standard input")
    where = cmd.add_mutually_exclusive_group()
    where.add_argument("-o", "--output", help="write here instead of standard output")
    where.add_argument("-i", "--in-place", action="store_true", help="overwrite the file")
    where.add_argument("-n", "--dry-run", action="store_true", help="only report; exit 1 if anything was found")
    cmd.add_argument("-f", "--format", choices=FORMATS, help="input format (default: from the name)")
    cmd.add_argument("-q", "--quiet", action="store_true", help="do not list what was removed")
    cmd.add_argument(
        "--aggressive", action="store_true", help="also drop 'Thanks for watching' without evidence against it"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.in_place and args.file == "-":
        print("whisper-ghosts: --in-place needs a file, not -", file=sys.stderr)
        return 2
    try:
        raw = sys.stdin.buffer.read() if args.file == "-" else Path(args.file).read_bytes()
        text = raw.decode("utf-8")
        output, result = clean_document(text, args.format or detect(args.file, text), aggressive=args.aggressive)
    except (OSError, ValueError) as error:
        print(f"whisper-ghosts: {args.file}: {error}", file=sys.stderr)
        return 2

    if not args.quiet:
        for finding in result.findings:
            print(_describe(finding), file=sys.stderr)
        print(f"{len(result.findings)} found in {args.file}", file=sys.stderr)
    if args.dry_run:
        return 1 if result.findings else 0

    data = output.encode("utf-8")
    if args.in_place:
        if result.findings:
            Path(args.file).write_bytes(data)
    elif args.output:
        Path(args.output).write_bytes(data)
    else:
        sys.stdout.buffer.write(data)
    return 0
