"""Text helpers: WER normalisation, speech-event tag stripping."""

from __future__ import annotations

import re
from typing import Iterable

# Inline non-speech event tags used in prompts, e.g. "(laughs)".
_EVENT_TAG_RE = re.compile(
    r"\((?:laughs?|laughing|chuckles?|chuckling|giggles?|giggling|sighs?|sighing|"
    r"gasps?|gasping|coughs?|coughing|clears throat|sniffs?|sobs?|cries|crying|"
    r"singing|humming|whispering|pause|beat)\)",
    re.IGNORECASE,
)

_APOSTROPHES = str.maketrans({
    "\u2019": "'",
    "\u2018": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2014": " ",
    "\u2013": " ",
    "\u2026": " ",
})


def normalize_teacher_text(text: str) -> str:
    """Text as the teacher actually consumes it (newlines -> spaces, whitespace collapsed).

    Mirrors VoxCPM2's ``_generate`` preprocessing; Echo's own normalisation is
    recorded separately from the pipeline's normalized transcript.
    """
    return re.sub(r"\s+", " ", text.replace("\n", " "))


def strip_event_tags(text: str) -> str:
    """Remove inline speech-event tags like ``(laughs)`` from a prompt."""
    return _EVENT_TAG_RE.sub(" ", text)


def normalize_for_wer(text: str) -> list[str]:
    """Normalise a transcript for word-error-rate scoring.

    Lowercases, drops event tags, punctuation, and collapses whitespace.
    Spoken numbers are assumed to already be written as words in prompts.
    """
    t = strip_event_tags(text).translate(_APOSTROPHES).lower()
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.split() if t else []


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(
                prev[j] + 1,          # deletion
                cur[j - 1] + 1,       # insertion
                prev[j - 1] + (r != h),  # substitution
            ))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> tuple[float, int, int]:
    """Return ``(wer, errors, n_ref_words)``.

    If the reference is empty, returns ``(0.0, 0, 0)`` when hyp is empty,
    else ``(1.0, len(hyp), 0)``.
    """
    r = normalize_for_wer(ref)
    h = normalize_for_wer(hyp)
    if not r:
        return (0.0 if not h else 1.0), len(h), 0
    errors = _edit_distance(r, h)
    return errors / len(r), errors, len(r)


def word_diff(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Small aligned diff for debugging filters; returns list of (op, word)."""
    r = normalize_for_wer(ref)
    h = normalize_for_wer(hyp)
    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (r[i - 1] != h[j - 1]),
            )
    out: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            out.append(("=" if r[i - 1] == h[j - 1] else "!", r[i - 1] + ("" if r[i - 1] == h[j - 1] else "/" + h[j - 1])))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            out.append(("-", r[i - 1]))
            i -= 1
        else:
            out.append(("+", h[j - 1]))
            j -= 1
    return list(reversed(out))


def has_speech_tag(text: str) -> bool:
    return bool(_EVENT_TAG_RE.search(text))


def iter_words(text: str) -> Iterable[str]:
    return iter(normalize_for_wer(text))
