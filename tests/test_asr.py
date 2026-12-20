from __future__ import annotations

from vdlib.asr import _ct2_device, word_timing_stats


def test_ct2_device_normalizes_cuda_strings():
    assert _ct2_device("cuda") == ("cuda", 0)
    assert _ct2_device("cuda:0") == ("cuda", 0)
    assert _ct2_device("cuda:1") == ("cuda", 1)
    assert _ct2_device("CUDA:1") == ("cuda", 1)
    assert _ct2_device("cpu") == ("cpu", 0)
    assert _ct2_device("") == ("cpu", 0)


def _w(text, start, end):
    return {"text": text, "start": start, "end": end}


def test_word_timing_stats_counts_pauses_and_rate():
    words = [_w("a", 0.0, 0.2), _w("b", 0.25, 0.5), _w("c", 1.0, 1.2), _w("d", 1.25, 1.5)]
    st = word_timing_stats(words)
    assert st["n_words"] == 4
    assert st["span_s"] == 1.5
    assert st["speech_s"] == 0.9
    assert st["speech_ratio"] == 0.6
    assert st["pause_count"] == 1          # 0.05 s gaps are below the 150 ms floor
    assert st["pause_total_s"] == 0.5
    assert st["pause_max_s"] == 0.5
    assert st["pause_mean_s"] == 0.5
    assert st["wps"] == 2.667


def test_word_timing_stats_handles_missing_or_degenerate_input():
    assert word_timing_stats(None) is None
    assert word_timing_stats([]) is None
    assert word_timing_stats([_w("a", 0.0, 0.2)]) is None
    assert word_timing_stats([_w("a", 1.0, 1.0), _w("b", 1.0, 1.0)]) is None
    words = [{"text": "a", "start": 0.0, "end": 0.2}, {"text": "b", "start": 0.2, "end": 0.4}]
    st = word_timing_stats(words)
    assert st["pause_count"] == 0 and st["speech_ratio"] == 1.0
