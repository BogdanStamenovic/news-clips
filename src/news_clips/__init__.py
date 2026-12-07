"""news-clips: find short, verified video clips (a person saying a quote, or b-roll for a
headline) from allowlisted news channels on YouTube."""

from __future__ import annotations

__version__ = "0.1.0"

from .cli import main
from .clips import ClipsError, NotFound, find_broll, find_quote

__all__ = [
    "ClipsError",
    "NotFound",
    "__version__",
    "find_broll",
    "find_quote",
    "main",
]
