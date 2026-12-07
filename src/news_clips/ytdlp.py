"""yt-dlp as a subprocess: search, metadata, audio and section downloads, block detection.

Real blocks are real: a bot check, a sign-in wall, a cookie or PO-token demand, or HTTP 429
is retried once, plainly, after a pause (to rule out a transient hiccup), and then raised as
Blocked. Nothing here spoofs headers, rotates user agents, uses proxies or reads browser
cookies, and nothing should be added that does.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlencode

from .home import ytdlp

BASE = ["--no-update", "--no-warnings", "--no-progress", "--ignore-config", "--no-playlist"]

# Order matters: the age gate also says "Sign in to confirm", but it is per video.
_PER_VIDEO = [
    (r"confirm your age|age-restricted|inappropriate for some users", "age-restricted"),
    (r"Private video", "private"),
    (r"members-only|Join this channel", "members-only"),
    (r"This live event|Premieres in|is_live|live stream recording is not available", "live/upcoming"),
    (r"Video unavailable|has been removed|not available in your country", "unavailable"),
]
_BLOCK = [
    r"Sign in to confirm you.?re not a bot", r"not a bot", r"HTTP Error 429",
    r"Too Many Requests", r"PO Token", r"po_token", r"--cookies", r"Sign in to confirm",
]


class Blocked(Exception):
    """YouTube refused automated access (bot check, sign-in wall, cookies/PO token, 429)."""


class VideoError(Exception):
    """One video cannot be used; the search moves on to the next candidate."""


def classify(stderr: str) -> tuple[str, str] | None:
    """('video'|'block', reason) for a yt-dlp ERROR, or None if there is no ERROR line."""
    errs = [ln for ln in stderr.splitlines() if ln.startswith("ERROR")]
    if not errs:
        return None
    text = "\n".join(errs)
    for pat, reason in _PER_VIDEO:
        if re.search(pat, text, re.I):
            return "video", reason
    for pat in _BLOCK:
        if re.search(pat, text, re.I):
            return "block", errs[-1][:300]
    return "video", errs[-1][:300]


def run(args: list[str], timeout: int = 600, log: Callable[[str], None] | None = None,
        _retried: bool = False) -> str:
    exe = ytdlp()
    if not exe:
        raise VideoError("yt-dlp not found")
    try:
        p = subprocess.run([exe, *BASE, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise VideoError(f"yt-dlp timed out after {timeout}s") from exc
    kind = classify(p.stderr) if p.returncode != 0 or "ERROR" in p.stderr else None
    if kind and kind[0] == "block":
        if not _retried:
            if log:
                log(f"yt-dlp looks blocked ({kind[1][:120]}); one plain retry in 8 s")
            time.sleep(8)
            return run(args, timeout, log, _retried=True)
        raise Blocked(kind[1])
    if p.returncode != 0:
        raise VideoError(kind[1] if kind else (p.stderr.strip().splitlines() or ["yt-dlp failed"])[-1][:300])
    return p.stdout


# YouTube results-page filters (the "sp" parameter): sort by upload date, or relevance within
# an upload-date window. The ytsearchdate: prefix is gone from current yt-dlp.
_SP = {"date": "CAI=", "week": "EgIIAw==", "month": "EgIIBA==", "year": "EgIIBQ=="}


def search(query: str, n: int, sort: str = "relevance", within: str | None = None,
           log: Callable[[str], None] | None = None) -> list[dict]:
    """Flat search hits. sort='date' is newest first; otherwise relevance, optionally limited
    to uploads within the last 'week', 'month' or 'year'."""
    sp = _SP["date"] if sort == "date" else _SP.get(within or "")
    if sp:
        target = "https://www.youtube.com/results?" + urlencode({"search_query": query, "sp": sp})
        out = run(["--flat-playlist", "-J", "-I", f"1:{n}", target], timeout=120, log=log)
    else:
        out = run(["--flat-playlist", "-J", f"ytsearch{n}:{query}"], timeout=120, log=log)
    return [e for e in json.loads(out).get("entries") or [] if e.get("id")]


def metadata(url: str, log: Callable[[str], None] | None = None) -> dict:
    return json.loads(run(["-j", "--skip-download", url], timeout=120, log=log))


def download_audio(url: str, dest_dir: Path, log: Callable[[str], None] | None = None) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = run(["-f", "bestaudio/best", "-o", str(dest_dir / "audio.%(ext)s"),
               "--print", "after_move:filepath", url], timeout=900, log=log)
    path = Path(out.strip().splitlines()[-1])
    if not path.is_file():
        raise VideoError("audio download produced no file")
    return path


def download_section(url: str, start: float, end: float, dest_dir: Path, max_height: int = 1080,
                     audio: bool = True, log: Callable[[str], None] | None = None) -> Path:
    """Exactly [start, end] of the video. --force-keyframes-at-cuts makes yt-dlp re-encode at
    the cut points, so the file starts at `start` and not at the previous keyframe; without it
    the clip would drift by up to a GOP (several seconds) from the aligned words."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fmt = (f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b" if audio
           else f"bv*[height<={max_height}]/b[height<={max_height}]/b")
    out = run(["-f", fmt, "--download-sections", f"*{start:.2f}-{end:.2f}",
               "--force-keyframes-at-cuts", "-o", str(dest_dir / "section.%(ext)s"),
               "--print", "after_move:filepath", url], timeout=900, log=log)
    path = Path(out.strip().splitlines()[-1])
    if not path.is_file():
        raise VideoError("section download produced no file")
    return path
