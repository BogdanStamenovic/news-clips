"""Find and cut verified quote clips and b-roll from allowlisted YouTube channels.

Every function takes a `log` callback and never prints. Results are plain dicts, ready to be
dumped as the CLI's JSON.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import ytdlp
from .align import align, content_tokens, content_words, normalize, overlap, proper_nouns, reported_speech
from .home import ffmpeg, home, load_channels
from .judge import available as judge_available
from .judge import judge
from .transcribe import Session

Log = Callable[[str], None]

MATCH_MIN = 0.85
QUOTE_PAD = 0.5
QUOTE_MAX_S = 20.0
BROLL_MAX_S = 8.0
RELEVANCE_MIN = 0.5


class ClipsError(Exception):
    """news-clips cannot run at all (missing tool, bad input)."""


class NotFound(Exception):
    def __init__(self, tried: list[dict], blocked: str | None = None) -> None:
        super().__init__("not found")
        self.tried = tried
        self.blocked = blocked


def slug(text: str, n: int = 40) -> str:
    return "-".join(normalize(text))[:n].strip("-") or "clip"


def _date(s: str | None) -> dt.date | None:
    if not s:
        return None
    try:
        return dt.datetime.strptime(s.replace("-", ""), "%Y%m%d").date()
    except ValueError:
        return None


def _scratch() -> Path:
    base = home() / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=base))


# ---------------------------------------------------------------- channels and candidates

class Allowlist:
    def __init__(self, official: list[str] | None = None) -> None:
        self.channels = load_channels()
        self.ids = {c["id"]: c["outlet"] for c in self.channels}
        self.names = {n.lower() for c in self.channels for n in c.get("names", [])}
        # --official-channel takes a channel id (UC...) or an @handle; the handle is resolved
        # against the full metadata's uploader_id, which YouTube keeps unique.
        self.official = [o if o.startswith(("UC", "@")) else "@" + o for o in official or []]

    def maybe(self, entry: dict) -> bool:
        """Cheap prefilter on a flat search entry. Collaboration uploads list "A and B" with no
        channel id, so a name contained in the channel string also passes to the full check."""
        cid, name = entry.get("channel_id"), (entry.get("channel") or "").lower()
        if cid in self.ids or cid in self.official:
            return True
        if (entry.get("uploader_id") or "").lower() in {o.lower() for o in self.official}:
            return True
        if cid is None:
            if not name:
                # YouTube sometimes serves search results without any channel info. Outlets
                # usually sign their titles ("... • FRANCE 24 English", "| DW News"); the full
                # metadata check by id still decides.
                title = (entry.get("title") or "").lower()
                return any(n in title for n in self.names if len(n) > 3)
            return any(n in name for n in self.names) or bool(self.official)
        return False

    def outlet(self, meta: dict) -> str | None:
        """The outlet name if the full metadata's channel is allowlisted, else None."""
        cid = meta.get("channel_id")
        if cid in self.ids:
            return self.ids[cid]
        handle = (meta.get("uploader_id") or "").lower()
        for o in self.official:
            if o == cid or o.lower() == handle:
                return f"official: {meta.get('channel')}"
        return None


def window(after: dt.date | None) -> str | None:
    """The narrowest YouTube upload-date filter that still covers --after."""
    if not after:
        return None
    days = (dt.date.today() - after).days
    return "week" if days <= 6 else "month" if days <= 30 else "year" if days <= 364 else None


def _collect(queries: list[dict], n: int, allow: Allowlist, log: Log,
             tried: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for qd in queries:
        q = qd["q"]
        log(f"search {q!r} ({qd['sort']}{', ' + qd['within'] if qd.get('within') else ''})")
        try:
            hits = ytdlp.search(q, n, qd["sort"], qd.get("within"), log)
        except ytdlp.VideoError as exc:
            log(f"search failed: {exc}")
            tried.append({"search": q, "reason": f"search failed: {exc}"})
            continue
        for e in hits:
            if e["id"] in seen:
                continue
            if allow.maybe(e):
                seen[e["id"]] = e
            elif len(tried) < 200:
                tried.append({"url": e.get("url"), "channel": e.get("channel"),
                              "title": e.get("title"), "reason": "channel not allowlisted"})
    return list(seen.values())


def _vet(entry: dict, allow: Allowlist, after: dt.date | None, max_dur: float, log: Log,
         tried: list[dict]) -> dict | None:
    url = entry.get("url") or f"https://www.youtube.com/watch?v={entry['id']}"
    rec = {"url": url, "channel": entry.get("channel"), "title": entry.get("title")}
    try:
        meta = ytdlp.metadata(url, log)
    except ytdlp.VideoError as exc:
        tried.append({**rec, "reason": f"metadata: {exc}"})
        return None
    outlet = allow.outlet(meta)
    up = _date(meta.get("upload_date"))
    rec.update(channel=meta.get("channel"), upload_date=meta.get("upload_date"))
    if not outlet:
        reason = f"channel {meta.get('channel')} ({meta.get('channel_id')}) not allowlisted"
    elif after and (not up or up < after):
        reason = f"uploaded {meta.get('upload_date')}, before {after}"
    elif meta.get("is_live") or meta.get("live_status") in ("is_live", "is_upcoming"):
        reason = "live or upcoming"
    elif not meta.get("duration") or meta["duration"] > max_dur:
        reason = f"duration {meta.get('duration')}s over the {max_dur:.0f}s limit"
    else:
        meta["_outlet"] = outlet
        return meta
    tried.append({**rec, "reason": reason})
    return None


# ---------------------------------------------------------------- ffmpeg helpers

def _ff(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    exe = ffmpeg()
    if not exe:
        raise ClipsError("ffmpeg not found")
    return subprocess.run([exe, "-hide_banner", "-nostdin", "-y", *args], capture_output=True,
                          text=True, timeout=timeout)


def _encode(src: Path, dst: Path, offset: float, dur: float, audio: bool) -> None:
    """H.264/AAC mp4 at source resolution, capped at 1080p (yt-dlp format already caps it)."""
    args = ["-ss", f"{offset:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
            "-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-vf", "scale=-2:'min(1080,ih)'"]
    args += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k"] if audio else ["-an"]
    p = _ff([*args, "-movflags", "+faststart", str(dst)])
    if p.returncode != 0 or not dst.is_file():
        raise ytdlp.VideoError(f"ffmpeg encode failed: {p.stderr.strip().splitlines()[-1:]}")


def _probe_duration(path: Path) -> float:
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    p = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except ValueError:
        return 0.0


def _extract_wav(src: Path, dst: Path) -> Path:
    p = _ff(["-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(dst)])
    if p.returncode != 0:
        raise ytdlp.VideoError("could not extract clip audio for verification")
    return dst


def _visual_check(path: Path) -> tuple[float, float]:
    """(frozen fraction, black fraction) of a clip, from ffmpeg freezedetect/blackdetect."""
    dur = _probe_duration(path) or 1.0
    p = _ff(["-i", str(path), "-vf", "freezedetect=n=0.003:d=1.5,blackdetect=d=0.5:pix_th=0.1",
             "-an", "-f", "null", "-"])
    frozen = sum(float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", p.stderr))
    if "freeze_start" in p.stderr and "freeze_end" not in p.stderr.split("freeze_start")[-1]:
        last = re.findall(r"freeze_start: ([\d.]+)", p.stderr)[-1]
        frozen += dur - float(last)
    black = sum(float(x) for x in re.findall(r"black_duration:([\d.]+)", p.stderr))
    return min(1.0, frozen / dur), min(1.0, black / dur)


# ---------------------------------------------------------------- quote

def quote_plan(speaker: str, text: str, after: dt.date | None, org: str | None = None,
               topic: str | None = None) -> dict:
    words = text.split()
    key = " ".join(words[:8])
    w = window(after)
    queries = [{"q": f"{speaker} {key}", "sort": "relevance", "within": w},
               {"q": f"{speaker} {org or ''}".strip(), "sort": "date"}]
    if topic:
        # The quote's own words are often generic ("they have him"); the story is not.
        sp = set(normalize(speaker))
        words = [x for x in content_words(topic) if x not in sp][:6]
        queries.append({"q": f"{speaker} {' '.join(words)}", "sort": "relevance", "within": w})
    return {"queries": queries,
            "after": str(after) if after else None, "normalised_quote": normalize(text)}


def find_quote(speaker: str, text: str, out: Path, after: dt.date | None = None,
               org: str | None = None, official: list[str] | None = None, n: int = 15,
               topic: str | None = None,
               max_candidates: int = 4, max_video_min: float = 45, device: str = "auto",
               language: str | None = None, use_judge: bool = True,
               log: Log = lambda m: None) -> dict:
    if not normalize(text):
        raise ClipsError("quote has no words")
    t0 = time.time()
    allow = Allowlist(official)
    tried: list[dict] = []
    plan = quote_plan(speaker, text, after, org, topic)
    surname = normalize(speaker)[-1] if normalize(speaker) else ""
    try:
        cands = _collect(plan["queries"], n, allow, log, tried)
        log(f"{len(cands)} allowlisted search hits; vetting metadata")
        vetted: list[dict] = []
        for e in cands:
            if len(vetted) >= max_candidates:
                break
            m = _vet(e, allow, after, max_video_min * 60, log, tried)
            if not m:
                continue
            blob = " ".join(normalize(f"{m.get('title')} {m.get('description')} {m.get('channel')}"))
            # Prefix test: "Schumer's" normalises to "schumers".
            if surname and not any(w.startswith(surname) for w in blob.split()):
                tried.append({"url": m["webpage_url"], "channel": m.get("channel"),
                              "title": m.get("title"), "reason": f"{speaker} not named in title/description"})
                continue
            vetted.append(m)
        if not vetted:
            raise NotFound(tried)

        work = _scratch()
        log(f"downloading audio of {len(vetted)} candidate(s)")

        def dl(m: dict) -> tuple[dict, Path | Exception]:
            try:
                return m, ytdlp.download_audio(m["webpage_url"], work / m["id"], log)
            except (ytdlp.VideoError, ytdlp.Blocked) as exc:
                return m, exc

        with ThreadPoolExecutor(max_workers=4) as ex:
            audios = list(ex.map(dl, vetted))
        for _, a in audios:
            if isinstance(a, ytdlp.Blocked):
                raise a

        with Session(device=device, language=language, log=log) as ses:
            for m, a in audios:
                rec = {"url": m["webpage_url"], "channel": m.get("channel"),
                       "title": m.get("title"), "upload_date": m.get("upload_date")}
                if isinstance(a, Exception):
                    tried.append({**rec, "reason": f"audio download: {a}"})
                    continue
                tr = ses.transcribe(a)
                log(f"transcribed {tr['audio_s']:.0f}s in {tr['secs']:.1f}s ({tr['device']}): {m.get('title')!r}")
                match = align(text, [tuple(w) for w in tr["words"]])
                if not match or match.score < MATCH_MIN:
                    tried.append({**rec, "reason": "quote not in transcript",
                                  "best_score": match.score if match else 0.0,
                                  "best_text": match.text if match else ""})
                    continue
                cue = reported_speech(match, speaker)
                if cue:
                    tried.append({**rec, "reason": f"reported speech: {cue}",
                                  "best_score": match.score, "best_text": match.text,
                                  "at_s": match.start_s})
                    continue
                check, check_reason = "heuristic", "judge disabled" if not use_judge else "claude CLI not found"
                if use_judge and judge_available():
                    log("asking the judge who is speaking")
                    verdict, why = judge(speaker, m.get("title") or "", m.get("channel") or "",
                                         match.preceding, " ".join(normalize(match.text)), match.following)
                    if verdict == "error":
                        log(f"judge failed ({why}); falling back to the text heuristics")
                        check_reason = f"judge error: {why}"
                    elif verdict != "speaker":
                        tried.append({**rec, "reason": f"judge: {verdict}: {why}",
                                      "best_score": match.score, "at_s": match.start_s})
                        continue
                    else:
                        check, check_reason = "judge", why
                span = match.end_s - match.start_s + 2 * QUOTE_PAD
                if span > QUOTE_MAX_S:
                    tried.append({**rec, "reason": f"quote spans {span:.1f}s, over the {QUOTE_MAX_S:.0f}s "
                                  "clip limit; pass a shorter excerpt", "best_score": match.score})
                    continue
                start = max(0.0, match.start_s - QUOTE_PAD)
                end = min(float(m["duration"]), match.end_s + QUOTE_PAD)
                try:
                    res = _cut_and_verify(m, text, start, end, out, work, ses, log)
                except ytdlp.VideoError as exc:
                    tried.append({**rec, "reason": f"cut: {exc}", "best_score": match.score})
                    continue
                if res is None:
                    tried.append({**rec, "reason": "cut clip failed re-verification",
                                  "best_score": match.score})
                    continue
                res.update(speaker_check=check, speaker_check_reason=check_reason,
                           context_before=" ".join(match.preceding.split()[-25:]),
                           context_after=" ".join(match.following.split()[:25]))
                res.update(found=True, kind="quote", speaker=speaker, quote=text,
                           outlet=m["_outlet"], whisper=f"{ses.model}/{ses.device}",
                           elapsed_s=round(time.time() - t0, 1), tried=tried)
                (out / (Path(res["path"]).stem + ".json")).write_text(json.dumps(res, indent=2, ensure_ascii=False))
                shutil.rmtree(work, ignore_errors=True)
                return res
        shutil.rmtree(work, ignore_errors=True)
        raise NotFound(tried)
    except ytdlp.Blocked as exc:
        raise NotFound(tried, blocked=str(exc)) from exc


def _cut_and_verify(m: dict, text: str, start: float, end: float, out: Path, work: Path,
                    ses: Session, log: Log) -> dict | None:
    sec = ytdlp.download_section(m["webpage_url"], start, end, work / m["id"] / "v", log=log)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"quote-{slug(text)}-{m['id']}-{int(start)}.mp4"
    # The section file already starts at `start` (forced keyframes), so offset 0.
    _encode(sec, dst, 0.0, end - start, audio=True)
    # Feedback loop: transcribe the finished file and align again. A clip that does not
    # itself contain the words (bad cut, drifted timestamps) is deleted, never returned.
    tr = ses.transcribe(_extract_wav(dst, work / m["id"] / "verify.wav"))
    v = align(text, [tuple(w) for w in tr["words"]])
    if not v or v.score < MATCH_MIN:
        log(f"re-verification failed (score {v.score if v else 0}); clip discarded")
        dst.unlink(missing_ok=True)
        return None
    dur = _probe_duration(dst)
    return {"path": str(dst.resolve()), "start_s": round(start, 2), "end_s": round(end, 2),
            "duration_s": round(dur, 2), "source_url": m["webpage_url"],
            "channel": m.get("channel"), "upload_date": m.get("upload_date"),
            "title": m.get("title"), "match_score": v.score, "transcript": v.text}


# ---------------------------------------------------------------- b-roll

def broll_plan(query: str, after: dt.date | None) -> dict:
    toks = content_tokens(query)
    words = content_words(query)
    w = window(after)
    queries = [{"q": " ".join(words[:8]), "sort": "date"}, {"q": query, "sort": "relevance", "within": w}]
    if len(words) > 4:
        # Short form ("highway tunnel fire china") catches outlets that phrase it differently.
        queries.append({"q": " ".join(words[:4]), "sort": "relevance", "within": w})
    return {"queries": queries,
            "tokens": toks, "proper_nouns": sorted(proper_nouns(query)),
            "after": str(after) if after else None}


def relevance(query: str, title: str, description: str) -> tuple[float, dict]:
    """Title token overlap with the headline, weighted 0.8, plus description overlap 0.2.
    The cheap second check: at least 2 shared title tokens, and when the headline has proper
    nouns, at least one of them in the title."""
    toks = content_tokens(query)
    t_score, t_shared = overlap(toks, title)
    d_score, _ = overlap(toks, description[:1500])
    score = round(0.8 * t_score + 0.2 * d_score, 3)
    pn = proper_nouns(query)
    ok = len(t_shared) >= 2 and (not pn or bool(pn & set(t_shared)))
    return score, {"title_shared": t_shared, "proper_nouns": sorted(pn), "passes_check": ok}


def find_broll(query: str, out: Path, after: dt.date | None = None, max_s: float = 8.0,
               n: int = 20, max_candidates: int = 3, allow_portrait: bool = False,
               log: Log = lambda m: None) -> dict:
    max_s = min(max_s, BROLL_MAX_S)
    if not content_tokens(query):
        raise ClipsError("headline has no content words")
    t0 = time.time()
    allow = Allowlist()
    tried: list[dict] = []
    plan = broll_plan(query, after)
    try:
        cands = _collect(plan["queries"], n, allow, log, tried)
        # Rank on the flat titles first so only the plausible few cost a metadata request.
        ranked = sorted(cands, key=lambda e: relevance(query, e.get("title") or "", "")[0], reverse=True)
        work = _scratch()
        checked = 0
        for e in ranked:
            if checked >= max_candidates:
                break
            pre, info = relevance(query, e.get("title") or "", "")
            if not info["passes_check"]:
                tried.append({"url": e.get("url"), "channel": e.get("channel"), "title": e.get("title"),
                              "reason": "title fails relevance check", "relevance": pre, **info})
                continue
            checked += 1
            m = _vet(e, allow, after, 20 * 60, log, tried)
            if not m:
                continue
            score, info = relevance(query, m.get("title") or "", m.get("description") or "")
            rec = {"url": m["webpage_url"], "channel": m.get("channel"), "title": m.get("title"),
                   "upload_date": m.get("upload_date"), "relevance": score, **info}
            if score < RELEVANCE_MIN or not info["passes_check"]:
                tried.append({**rec, "reason": f"relevance {score} below {RELEVANCE_MIN}"})
                continue
            if not allow_portrait and (m.get("height") or 0) > (m.get("width") or 0):
                # Shorts: vertical, with burned-in captions; wrong shape for a 16:9 brief.
                tried.append({**rec, "reason": f"portrait {m.get('width')}x{m.get('height')}"})
                continue
            dur = float(m["duration"])
            # Skip the opening (anchor intro, lower third); later offsets if the cut is a
            # frozen or black frame.
            for start in (10.0, 25.0, dur * 0.4):
                if start + max_s > dur - 2:
                    continue
                try:
                    sec = ytdlp.download_section(m["webpage_url"], start, start + max_s,
                                                 work / m["id"] / f"s{int(start)}", audio=False, log=log)
                    out.mkdir(parents=True, exist_ok=True)
                    dst = out / f"broll-{slug(query)}-{m['id']}-{int(start)}.mp4"
                    _encode(sec, dst, 0.0, max_s, audio=False)
                except ytdlp.VideoError as exc:
                    tried.append({**rec, "reason": f"cut at {start:.0f}s: {exc}"})
                    break
                frozen, black = _visual_check(dst)
                if frozen > 0.5 or black > 0.5:
                    log(f"cut at {start:.0f}s is {frozen:.0%} frozen, {black:.0%} black; trying later")
                    dst.unlink(missing_ok=True)
                    continue
                res = {"found": True, "kind": "broll", "path": str(dst.resolve()),
                       "start_s": round(start, 2), "end_s": round(start + max_s, 2),
                       "duration_s": round(_probe_duration(dst), 2), "source_url": m["webpage_url"],
                       "channel": m.get("channel"), "upload_date": m.get("upload_date"),
                       "title": m.get("title"), "match_score": score, "transcript": None,
                       "outlet": m["_outlet"], "query": query, "relevance_detail": info,
                       "elapsed_s": round(time.time() - t0, 1), "tried": tried}
                (out / (dst.stem + ".json")).write_text(json.dumps(res, indent=2, ensure_ascii=False))
                shutil.rmtree(work, ignore_errors=True)
                return res
            else:
                tried.append({**rec, "reason": "no usable (non-frozen, non-black) section"})
        shutil.rmtree(work, ignore_errors=True)
        raise NotFound(tried)
    except ytdlp.Blocked as exc:
        raise NotFound(tried, blocked=str(exc)) from exc
