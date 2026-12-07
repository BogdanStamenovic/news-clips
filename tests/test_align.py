from __future__ import annotations

from news_clips.align import align, content_tokens, normalize, overlap, proper_nouns, reported_speech


def words(text: str, t0: float = 0.0, step: float = 0.4) -> list[tuple[str, float, float]]:
    return [(w, round(t0 + i * step, 2), round(t0 + i * step + 0.3, 2)) for i, w in enumerate(text.split())]


def test_normalize_folds_case_punctuation_cyrillic_and_diacritics() -> None:
    assert normalize("Don't — Underestimate it!") == ["dont", "underestimate", "it"]
    assert normalize("Ђоковић šešelj") == normalize("Djokovic Seselj")
    assert normalize("uh, so um yes") == ["so", "yes"]


def test_exact_match_scores_one_with_word_times() -> None:
    tr = words("and then he said nothing. do not ignore this. do not underestimate it. thank you", t0=10)
    m = align("Do not ignore this. Do not underestimate it.", tr)
    assert m is not None and m.score == 1.0
    assert m.start_s == tr[5][1] and m.end_s == tr[12][2]
    assert m.text.startswith("do not ignore")


def test_small_transcription_differences_still_pass() -> None:
    tr = words("passing the baton doesn't mean tossing it over to my colleague and saying here you go do it")
    m = align("Passing the baton doesn't mean tossing it over to my colleagues and saying, here you go, do it.", tr)
    assert m is not None and m.score >= 0.85


def test_different_sentence_fails_threshold() -> None:
    tr = words("we will not ignore the threat but we cannot overstate it either today")
    m = align("Do not ignore this. Do not underestimate it.", tr)
    assert m is None or m.score < 0.85


def test_reported_speech_cues() -> None:
    tr = words("cloudflare ceo matthew prince wrote do not ignore this do not underestimate it on x")
    m = align("Do not ignore this. Do not underestimate it.", tr)
    assert m is not None and reported_speech(m, "Matthew Prince") == "preceded by 'wrote'"
    tr = words("do not ignore this do not underestimate it that is the warning from prince today")
    m = align("Do not ignore this. Do not underestimate it.", tr)
    assert m is not None and reported_speech(m, "Matthew Prince") is not None
    tr = words("i am ready and i am fired up this is where i pass the baton there is a new generation")
    m = align("This is where I pass the baton.", tr)
    assert m is not None and reported_speech(m, "Chuck Schumer") is None


def test_relevance_tokens() -> None:
    q = "Highway tunnel fire in China kills 26, state media reports"
    toks = content_tokens(q)
    assert "tunnel" in toks and "in" not in toks
    score, shared = overlap(toks, "Highway tunnel fire in China kills 26 | DW News")
    assert score > 0.5 and "china" in shared
    assert proper_nouns("Fighter jet downed near Hormuz was friendly fire") == {"hormuz"}
    assert proper_nouns("Fighter Jet Downed Near Hormuz Was Friendly Fire") == set()
