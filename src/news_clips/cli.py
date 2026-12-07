"""Command-line interface for news-clips.

stdout carries exactly one JSON document per run (the result); all progress, warnings and
errors go to stderr.
Exit codes: 0 found / healthy, 1 nothing verified found, blocked, or doctor found a problem,
2 usage error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from . import __version__
from .clips import (
    BROLL_MAX_S,
    MATCH_MIN,
    QUOTE_MAX_S,
    Allowlist,
    ClipsError,
    NotFound,
    broll_plan,
    find_broll,
    find_quote,
    quote_plan,
)
from .home import (
    CPU_MODEL,
    GPU_LOCK,
    GPU_MODEL,
    ffmpeg,
    home,
    nvidia_present,
    worker_env,
    worker_python,
    ytdlp,
)
from .transcribe import TranscribeError


class _UsageError(Exception):
    pass


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _date(s: str) -> dt.date:
    try:
        return dt.date.fromisoformat(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a YYYY-MM-DD date: {s}") from exc


def _build_parser() -> argparse.ArgumentParser:
    p = _ArgumentParser(prog="news-clips", description=(
        "Find short, verified video clips for a news brief: a person saying a quote, or "
        "silent b-roll for a headline, from allowlisted news channels on YouTube."))
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_ArgumentParser)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--after", type=_date, help="only uploads on or after this date")
        sp.add_argument("--out", type=Path, help="output directory (required unless --dry-run)")
        sp.add_argument("--dry-run", action="store_true", help="print what would be searched; no network")
        sp.add_argument("-v", "--verbose", action="store_true", help="detailed progress on stderr")
        sp.add_argument("-q", "--quiet", action="store_true", help="no progress on stderr")

    q = sub.add_parser("quote", help="a verified clip of SPEAKER saying TEXT")
    q.add_argument("--speaker", required=True)
    q.add_argument("--text", required=True, help="the verbatim quote")
    q.add_argument("--org", help="speaker's organisation, added to the by-date search")
    q.add_argument("--topic", help="the story's headline; adds a speaker + topic search")
    q.add_argument("--official-channel", action="append", default=[], metavar="ID_OR_HANDLE",
                   help="also accept this channel (UC... id or @handle), e.g. the speaker's own")
    q.add_argument("--lang", help="whisper language code (default: detect)")
    q.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    q.add_argument("--no-judge", action="store_true",
                   help="skip the claude -p speaker check (text heuristics only)")
    q.add_argument("--max-candidates", type=int, default=4, help="videos to transcribe (default 4)")
    q.add_argument("--max-video-min", type=float, default=45, help="skip longer videos (default 45)")
    common(q)

    b = sub.add_parser("broll", help="silent footage for a headline")
    b.add_argument("--query", required=True, help="the news headline")
    b.add_argument("--max-s", type=float, default=BROLL_MAX_S, help=f"clip length, at most {BROLL_MAX_S:.0f}")
    b.add_argument("--max-candidates", type=int, default=3)
    b.add_argument("--allow-portrait", action="store_true", help="accept vertical videos (Shorts)")
    common(b)

    sub.add_parser("doctor", help="check yt-dlp, ffmpeg, the whisper worker and the GPU")
    return p


def _emit(obj: dict) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def doctor() -> tuple[bool, dict]:
    checks: dict[str, dict] = {}
    y = ytdlp()
    if y:
        v = subprocess.run([y, "--version"], capture_output=True, text=True).stdout.strip()
        age = None
        if re.match(r"\d{4}\.\d\d\.\d\d", v):
            age = (dt.date.today() - dt.date.fromisoformat(v[:10].replace(".", "-"))).days
        checks["yt-dlp"] = {"ok": True, "path": y, "version": v, "age_days": age,
                            "note": "YouTube breaks old yt-dlp; update it (uv tool upgrade yt-dlp)"
                            if age and age > 60 else None}
    else:
        checks["yt-dlp"] = {"ok": False, "note": "not found; uv tool install yt-dlp"}
    f = ffmpeg()
    enc = subprocess.run([f, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout if f else ""
    checks["ffmpeg"] = {"ok": bool(f) and "libx264" in enc and shutil.which("ffprobe") is not None,
                        "path": f, "libx264": "libx264" in enc}
    py = worker_python()
    w: dict = {"ok": False, "python": str(py)}
    if py.exists():
        code = ("import faster_whisper, ctranslate2, json; print(json.dumps({'fw': faster_whisper.__version__,"
                "'cuda_devices': ctranslate2.get_cuda_device_count()}))")
        r = subprocess.run([str(py), "-I", "-c", code], capture_output=True, text=True, env=worker_env())
        if r.returncode == 0:
            w.update(json.loads(r.stdout), ok=True)
        else:
            w["error"] = r.stderr.strip().splitlines()[-1:] if r.stderr else "import failed"
    checks["whisper-worker"] = w
    hf = home() / "hf/hub"
    cached = sorted(p.name for p in hf.glob("models--*")) if hf.is_dir() else []
    checks["models"] = {"ok": True, "gpu_model": GPU_MODEL, "cpu_model": CPU_MODEL, "cached": cached}
    checks["gpu"] = {"ok": True, "nvidia": nvidia_present(), "lock": GPU_LOCK or None}
    free = shutil.disk_usage(home()).free / 2**30 if home().exists() else 0
    checks["home"] = {"ok": home().exists(), "path": str(home()), "free_gb": round(free, 1)}
    try:
        n = len(Allowlist().channels)
        checks["allowlist"] = {"ok": n > 0, "channels": n}
    except Exception as exc:  # a broken user channels.toml should show up here, not crash
        checks["allowlist"] = {"ok": False, "error": str(exc)}
    ok = all(c["ok"] for c in checks.values())
    return ok, {"ok": ok, "version": __version__, "checks": checks}


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.cmd != "doctor" and not args.dry_run and not args.out:
            raise _UsageError("--out is required unless --dry-run")
        if args.cmd == "broll" and not 1 <= args.max_s <= BROLL_MAX_S:
            raise _UsageError(f"--max-s must be between 1 and {BROLL_MAX_S:.0f}")
    except _UsageError as exc:
        print(f"news-clips: error: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "doctor":
        ok, rep = doctor()
        _emit(rep)
        return 0 if ok else 1

    def log(message: str) -> None:
        if not args.quiet:
            print(f"news-clips: {message}", file=sys.stderr, flush=True)

    if args.dry_run:
        plan = (quote_plan(args.speaker, args.text, args.after, args.org, args.topic) if args.cmd == "quote"
                else broll_plan(args.query, args.after))
        allow = Allowlist(getattr(args, "official_channel", None))
        plan.update(dry_run=True, cmd=args.cmd, allowlisted_channels=len(allow.channels),
                    official_channels=allow.official, match_min=MATCH_MIN,
                    max_clip_s=QUOTE_MAX_S if args.cmd == "quote" else min(args.max_s, BROLL_MAX_S),
                    whisper={"gpu": GPU_MODEL, "cpu": CPU_MODEL, "nvidia": nvidia_present(),
                             "lock": GPU_LOCK or None} if args.cmd == "quote" else None)
        _emit(plan)
        return 0

    t0 = time.time()
    try:
        if args.cmd == "quote":
            res = find_quote(args.speaker, args.text, args.out, after=args.after, org=args.org,
                             official=args.official_channel, topic=args.topic,
                             max_candidates=args.max_candidates,
                             max_video_min=args.max_video_min, device=args.device,
                             language=args.lang, use_judge=not args.no_judge, log=log)
        else:
            res = find_broll(args.query, args.out, after=args.after, max_s=args.max_s,
                             max_candidates=args.max_candidates,
                             allow_portrait=args.allow_portrait, log=log)
    except NotFound as nf:
        out: dict = {"found": False, "elapsed_s": round(time.time() - t0, 1), "tried": nf.tried}
        if nf.blocked:
            out["blocked"] = nf.blocked
            log(f"YouTube blocked automated access: {nf.blocked}")
        _emit(out)
        return 1
    except (ClipsError, TranscribeError) as exc:
        print(f"news-clips: error: {exc}", file=sys.stderr)
        _emit({"found": False, "error": str(exc), "elapsed_s": round(time.time() - t0, 1), "tried": []})
        return 1
    if not args.verbose:
        res["tried"] = [t for t in res["tried"] if t.get("reason") != "channel not allowlisted"]
    _emit(res)
    return 0
