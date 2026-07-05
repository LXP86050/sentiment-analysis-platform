"""Text preprocessing for the sentiment pipeline.

Mirrors the production preprocessing described in the portfolio:
lowercase -> strip HTML/special chars -> tokenize -> remove stopwords ->
lemmatize -> (TF-IDF happens downstream in the sklearn Pipeline).

NLTK is used when its data is available; if it is not (e.g. an offline CI
box), the module degrades gracefully to a built-in stopword list and skips
lemmatization so training/inference still run.
"""
from __future__ import annotations

import re
from functools import lru_cache

# ---------------------------------------------------------------------------
# Optional NLTK wiring
# ---------------------------------------------------------------------------
_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "its", "of", "on", "or", "such", "that", "the", "their",
    "then", "there", "these", "they", "this", "to", "was", "will", "with", "i",
    "me", "my", "we", "you", "your", "he", "she", "him", "her", "them", "so",
    "just", "have", "has", "had", "do", "does", "did", "am", "were", "been",
}

_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WS_RE = re.compile(r"\s+")


def ensure_nltk() -> None:
    """Best-effort download of the NLTK corpora we rely on."""
    try:
        import nltk

        for pkg, path in (
            ("stopwords", "corpora/stopwords"),
            ("wordnet", "corpora/wordnet"),
            ("omw-1.4", "corpora/omw-1.4"),
        ):
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pkg, quiet=True)
    except Exception:
        # NLTK not installed or download blocked — fallbacks handle it.
        pass


@lru_cache(maxsize=1)
def _stopwords() -> frozenset:
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    except Exception:
        return frozenset(_FALLBACK_STOPWORDS)


@lru_cache(maxsize=1)
def _lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer

        lem = WordNetLemmatizer()
        lem.lemmatize("tests")  # force-load wordnet; raises if unavailable
        return lem
    except Exception:
        return None


def preprocess(text: str) -> str:
    """Normalize a single review into a cleaned, space-joined token string."""
    if not text:
        return ""
    text = text.lower()
    text = _HTML_RE.sub(" ", text)          # drop HTML tags
    text = _NON_ALPHA_RE.sub(" ", text)     # keep letters only
    tokens = _WS_RE.sub(" ", text).strip().split()

    stop = _stopwords()
    lem = _lemmatizer()
    cleaned = []
    for tok in tokens:
        if len(tok) <= 2 or tok in stop:
            continue
        cleaned.append(lem.lemmatize(tok) if lem is not None else tok)
    return " ".join(cleaned)


if __name__ == "__main__":
    ensure_nltk()
    samples = [
        "This product is <b>absolutely amazing</b>, I loved it!!!",
        "Terrible quality. It broke after two days and support ignored me.",
        "It's okay. Does the job, nothing special.",
    ]
    for s in samples:
        print(f"{s!r}\n  -> {preprocess(s)!r}\n")
