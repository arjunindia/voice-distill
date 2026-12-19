from __future__ import annotations

from vdlib.textnorm import (
    has_speech_tag,
    normalize_for_wer,
    normalize_teacher_text,
    strip_event_tags,
    wer,
    word_diff,
)


def test_normalize_strips_punctuation_unicode_and_case():
    text = "  \u201cWait\u2014you\u2019re SERIOUS?!\u201d  "
    assert normalize_for_wer(text) == ["wait", "you're", "serious"]


def test_normalize_teacher_text_matches_teacher_preprocessing():
    assert normalize_teacher_text("line one\nline two") == "line one line two"
    assert normalize_teacher_text("  spaced\t\tout  ") == " spaced out "
    assert normalize_teacher_text("(laughs) Keep tags.") == "(laughs) Keep tags."


def test_event_tags_are_removed_and_detected():
    text = "(laughs) You really thought I'd fall for that? (sighs) Think again."
    assert has_speech_tag(text)
    assert strip_event_tags(text).split() == ["You", "really", "thought", "I'd", "fall", "for", "that?", "Think", "again."]
    assert normalize_for_wer(text) == ["you", "really", "thought", "i'd", "fall", "for", "that", "think", "again"]


def test_wer_exact_and_substitution():
    assert wer("Hello there, friend!", "hello there friend") == (0.0, 0, 3)
    w, errors, n = wer("one two three four", "one two three five")
    assert (w, errors, n) == (0.25, 1, 4)


def test_wer_ignores_requested_non_speech_tags():
    ref = "(laughs) You really thought I'd fall for that?"
    hyp = "You really thought I'd fall for that?"
    assert wer(ref, hyp) == (0.0, 0, 7)


def test_wer_handles_empty_reference():
    assert wer("", "") == (0.0, 0, 0)
    assert wer("", "unexpected words")[0] == 1.0


def test_word_diff_marks_substitution():
    d = word_diff("a b c", "a x c")
    assert d == [("=", "a"), ("!", "b/x"), ("=", "c")]
