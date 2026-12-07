"""Second opinion on who is speaking: an LLM reads the transcript around the match.

Word alignment proves the words are in the audio, not that the named person says them. News
packages routinely have an anchor read a quote aloud (CNN opened a 2026-12-03 package by
reading Matthew Prince's X post verbatim; the aligner scored it 1.0). The surrounding
transcript usually gives it away ("that's what the Cloudflare CEO just posted"), so a model
reads it and answers speaker / reported / unclear. Only "speaker" lets a clip through.

Keyless: runs `claude -p`. Without the claude CLI the check degrades to the text heuristics
in align.reported_speech, and the result says so (speaker_check: "heuristic").
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile

MODEL = os.environ.get("NEWS_CLIPS_JUDGE_MODEL", "sonnet")

PROMPT = """You check news video transcripts. Decide whether the quoted passage, marked with
[[ ]], is spoken aloud by {speaker} in person (live, in an interview, speech, press
conference, or a played recording of them speaking), or whether someone else (an anchor,
reporter, narrator, voice-over, or interpreter) is reading or paraphrasing it.

Video title: {title}
Channel: {channel}
Transcript excerpt (automatic, lowercase, no punctuation):
{before} [[ {quote} ]] {after}

Answer with one line of JSON and nothing else:
{{"verdict": "speaker" | "reported" | "unclear", "reason": "<one short sentence>"}}"""


def available() -> bool:
    return shutil.which("claude") is not None


def judge(speaker: str, title: str, channel: str, before: str, quote: str, after: str,
          timeout: int = 120) -> tuple[str, str]:
    """(verdict, reason). verdict is 'speaker', 'reported', 'unclear' or 'error'."""
    exe = shutil.which("claude")
    if not exe:
        return "error", "claude CLI not found"
    prompt = PROMPT.format(speaker=speaker, title=title, channel=channel, before=before,
                           quote=quote, after=after)
    try:
        # A scratch cwd so no project CLAUDE.md or settings leak into the judgement.
        with tempfile.TemporaryDirectory() as cwd:
            p = subprocess.run([exe, "-p", "--model", MODEL, "--no-session-persistence"],
                               input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return "error", f"judge timed out after {timeout}s"
    m = re.search(r"\{.*\}", p.stdout, re.S)
    if p.returncode != 0 or not m:
        return "error", (p.stderr or p.stdout).strip()[-200:] or "no answer"
    try:
        ans = json.loads(m.group(0))
    except json.JSONDecodeError:
        return "error", f"unparseable answer: {p.stdout.strip()[:200]}"
    v = str(ans.get("verdict", "")).lower()
    return (v if v in ("speaker", "reported", "unclear") else "error"), str(ans.get("reason", ""))[:300]
