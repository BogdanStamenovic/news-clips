from __future__ import annotations

import json

import pytest

from news_clips.cli import main
from news_clips.clips import Allowlist, relevance


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "news-clips" in capsys.readouterr().out


def test_out_required_without_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["quote", "--speaker", "X Y", "--text", "hello there"]) == 2


def test_broll_max_s_capped() -> None:
    assert main(["broll", "--query", "a b c", "--max-s", "12", "--dry-run"]) == 2


def test_quote_dry_run_makes_no_network_calls(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("network")

    monkeypatch.setattr("news_clips.ytdlp.run", boom)
    rc = main(["quote", "--speaker", "Matthew Prince", "--text", "Do not ignore this.", "--org", "Cloudflare",
               "--after", "2026-12-01", "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["queries"][0]["q"].startswith("Matthew Prince Do not")
    assert plan["after"] == "2026-12-01" and plan["match_min"] == 0.85


def test_bad_date_is_usage_error() -> None:
    assert main(["broll", "--query", "x y", "--after", "yesterday", "--dry-run"]) == 2


def test_allowlist_matches_by_id_not_name() -> None:
    a = Allowlist(["@cloudflare"])
    assert a.outlet({"channel_id": "UC16niRr50-MSBwiO3YDb3RA", "channel": "anything"}) == "BBC"
    assert a.outlet({"channel_id": "UCfake", "channel": "BBC News"}) is None
    assert a.outlet({"channel_id": "UCx", "uploader_id": "@Cloudflare", "channel": "Cloudflare"})
    assert a.maybe({"channel_id": None, "channel": "CNBC International and CNBC Make It"})
    assert a.maybe({"channel_id": None, "channel": None, "title": "Iran women ride • FRANCE 24 English"})
    assert not a.maybe({"channel_id": None, "channel": None, "title": "Iran women ride motorcycles"})


def test_relevance_requires_proper_noun_when_present() -> None:
    _, info = relevance("Fighter jet downed near Hormuz", "Fighter jet crashes in Texas", "")
    assert not info["passes_check"]
    _, info = relevance("Fighter jet downed near Hormuz", "Jet shot down near Hormuz", "")
    assert info["passes_check"]


def test_search_window_covers_after() -> None:
    import datetime as dt

    from news_clips.clips import window

    today = dt.date.today()
    assert window(None) is None
    assert window(today - dt.timedelta(days=3)) == "week"
    assert window(today - dt.timedelta(days=20)) == "month"
    assert window(today - dt.timedelta(days=400)) is None


def test_topic_adds_a_query(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["quote", "--speaker", "Donald Trump", "--text", "They have him.", "--topic",
                 "Pilot rescued after US jet downed near Hormuz", "--dry-run"]) == 0
    qs = json.loads(capsys.readouterr().out)["queries"]
    assert len(qs) == 3 and qs[2]["q"].startswith("Donald Trump pilot rescued")
