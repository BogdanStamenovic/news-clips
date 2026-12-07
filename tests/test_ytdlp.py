from __future__ import annotations

from news_clips.ytdlp import classify


def test_bot_check_is_a_block() -> None:
    err = "ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies-from-browser"
    assert classify(err)[0] == "block"


def test_429_is_a_block() -> None:
    assert classify("ERROR: Unable to download webpage: HTTP Error 429: Too Many Requests")[0] == "block"


def test_age_gate_is_per_video_not_a_block() -> None:
    assert classify("ERROR: [youtube] abc: Sign in to confirm your age. This video may be inappropriate")[0] == "video"


def test_warnings_alone_are_not_errors() -> None:
    assert classify("WARNING: [youtube] Some formats may be missing (PO Token)") is None
