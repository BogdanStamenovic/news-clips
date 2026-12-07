"""Text normalisation, fuzzy quote-to-transcript word alignment, and headline relevance.

Pure functions, no I/O. The alignment score is an F1 over words: 2*M / (len(quote) +
len(window)), where M is the longest common subsequence of fuzzy-equal words. Fuzzy-equal
means identical, or both at least 4 characters with a difflib ratio of 0.8 or more (so
"underestimate" matches "under-estimate" split differently, but "this" never matches "his").
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

FILLERS = {"uh", "um", "er", "ah", "erm", "hmm", "mm"}

# Serbian Cyrillic to Latin, then diacritics are stripped, so a Cyrillic RTS transcript
# compares equal to a Latin quote.
_CYR = dict(zip(
    "абвгдђежзијклљмнњопрстћуфхцчџш",
    ["a", "b", "v", "g", "d", "dj", "e", "z", "z", "i", "j", "k", "l", "lj", "m", "n", "nj",
     "o", "p", "r", "s", "t", "c", "u", "f", "h", "c", "c", "dz", "s"], strict=True,
))

# Words that, right before a matched quote, mean someone else is reading it out.
REPORTED_CUES = {
    "said", "says", "saying", "quote", "quoting", "quoted", "wrote", "writes", "tweeted",
    "posted", "stated", "states", "told", "declared", "warned", "warns", "warning", "added",
    "according", "writing", "tweet", "post",
    "rekao", "rekla", "izjavio", "izjavila", "napisao", "napisala", "kaze", "navodi",
}

STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being it
its this that these those there here he she they we you i his her their our your my me him
them us not no yes do does did done has have had will would can could should may might must
over under after before about into than then so such just also more most very new says said
say up out off down what who whom which when where why how all any both each few other some
own same too only now vs via amid news live latest update updates video watch full report
i u na je se da za od sa su ne o po iz kao ali ili sto što li bi će ce jos još
""".split())


def _fold(text: str) -> str:
    text = "".join(_CYR.get(ch, ch) for ch in text.lower())
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def normalize(text: str) -> list[str]:
    """Lowercase, fold Cyrillic and diacritics, drop apostrophes, split on non-alphanumerics."""
    text = _fold(text).replace("'", "").replace("’", "")
    return [w for w in re.split(r"[^a-z0-9]+", text) if w and w not in FILLERS]


@lru_cache(maxsize=200_000)
def word_eq(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) < 4 or len(b) < 4:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8


@dataclass
class Match:
    score: float
    start_idx: int
    end_idx: int  # inclusive, index into the timed word list
    start_s: float
    end_s: float
    text: str
    preceding: str  # up to 60 normalised words before the match
    following: str  # up to 60 normalised words after it


def _flatten(words: list[tuple[str, float, float]]) -> list[tuple[str, float, float, int]]:
    """Normalise whisper words; one whisper token can become several words ("U.S.-led")."""
    out = []
    for i, (w, s, e) in enumerate(words):
        for n in normalize(w):
            out.append((n, s, e, i))
    return out


def align(quote: str, words: list[tuple[str, float, float]], slack: float = 0.3) -> Match | None:
    """Best window of `words` (whisper [word, start, end]) matching `quote`, or None."""
    q = normalize(quote)
    t = _flatten(words)
    n = len(q)
    if n == 0 or not t:
        return None
    lmax = n + max(3, int(n * slack))
    anchors = set(q[: min(3, n)])
    best: tuple[float, int, int] | None = None  # (score, i, L)
    for i in range(len(t)):
        if not any(word_eq(t[i][0], a) for a in anchors):
            continue
        window = [x[0] for x in t[i:i + lmax]]
        # LCS DP over quote x window; prev[j] = LCS(q[:k], window[:j]).
        prev = [0] * (len(window) + 1)
        for k in range(n):
            cur = [0] * (len(window) + 1)
            qk = q[k]
            for j in range(len(window)):
                cur[j + 1] = prev[j] + 1 if word_eq(qk, window[j]) else max(prev[j + 1], cur[j])
            prev = cur
        for length in range(1, len(window) + 1):
            score = 2 * prev[length] / (n + length)
            if best is None or score > best[0] + 1e-9:
                best = (score, i, length)
    if best is None:
        return None
    score, i, length = best
    j = i + length - 1
    pre = " ".join(x[0] for x in t[max(0, i - 60):i])
    post = " ".join(x[0] for x in t[j + 1:j + 61])
    return Match(
        score=round(score, 3), start_idx=t[i][3], end_idx=t[j][3], start_s=t[i][1],
        end_s=t[j][2], text=" ".join(w for w, _, _ in words[t[i][3]:t[j][3] + 1]),
        preceding=pre, following=post,
    )


def reported_speech(match: Match, speaker: str = "") -> str | None:
    """Why the match looks like someone else reading the quote out, or None.

    Text heuristics only: an attribution cue in the 5 words before ("he said: ..."), or a cue
    or the speaker's own surname in the 10 words after ("..., Prince wrote on X"). People
    rarely say their own surname right after a sentence; reporters do it all the time.
    """
    before = match.preceding.split()[-5:]
    after = match.following.split()[:10]
    for w in reversed(before):
        if w in REPORTED_CUES:
            return f"preceded by {w!r}"
    names = normalize(speaker)
    surname = names[-1] if names else ""
    for w in after:
        if w in REPORTED_CUES:
            return f"followed by {w!r}"
        if surname and len(surname) > 2 and w.startswith(surname):
            return f"followed by the speaker's name {w!r}"
    return None


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w


def content_words(text: str) -> list[str]:
    """Headline words worth searching for: no stopwords, no short words, no small numbers."""
    out: list[str] = []
    for w in normalize(text):
        if len(w) < 3 or w in STOPWORDS or (w.isdigit() and len(w) < 4) or w in out:
            continue
        out.append(w)
    return out


def content_tokens(text: str) -> list[str]:
    """content_words, crudely singularised, for overlap scoring."""
    seen: list[str] = []
    for w in content_words(text):
        s = _stem(w)
        if s not in seen:
            seen.append(s)
    return seen


def proper_nouns(text: str) -> set[str]:
    """Capitalised non-initial words, unless the headline is Title Case (then: empty)."""
    raw = re.findall(r"[^\W\d_][\w'’-]*", text)
    if len(raw) < 2:
        return set()
    caps = [w for w in raw[1:] if w[0].isupper()]
    if len(caps) > 0.6 * (len(raw) - 1):
        return set()
    return {_stem(t) for w in caps for t in normalize(w) if len(t) >= 3 and t not in STOPWORDS}


def overlap(query_tokens: list[str], text: str) -> tuple[float, list[str]]:
    toks = set(content_tokens(text))
    shared = [q for q in query_tokens if q in toks or any(word_eq(q, t) for t in toks)]
    return (len(shared) / len(query_tokens) if query_tokens else 0.0), shared
