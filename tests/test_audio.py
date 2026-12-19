from __future__ import annotations

import math

import numpy as np
import soundfile as sf

from helpers import silence, tone
from vdlib.audio import (
    db,
    energy_stats,
    fade,
    load_audio,
    normalize_peak,
    peak,
    resample,
    save_flac_atomic,
    signal_stats,
    trim_silence,
)


def test_load_audio_downmixes_stereo_and_keeps_native_sr(tmp_path):
    sr = 48000
    left = tone(sr, 0.5, amp=0.5)
    right = np.zeros_like(left)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1), sr, subtype="PCM_16")
    x, fs = load_audio(str(path), sr=None)
    assert fs == sr
    assert x.ndim == 1 and x.dtype == np.float32
    assert 0.2 < float(np.max(np.abs(x))) < 0.3  # (left + 0) / 2


def test_resample_48k_to_44k_preserves_duration():
    x = tone(48000, 1.0, amp=0.4)
    y = resample(x, 48000, 44100)
    assert y.dtype == np.float32
    assert y.size == 44100
    y2 = resample(y, 44100, 48000)
    assert abs(y2.size - 48000) <= 1


def test_trim_silence_keeps_padding():
    sr = 44100
    x = np.concatenate([silence(sr, 0.5), tone(sr, 1.0, amp=0.4), silence(sr, 0.7)])
    y = trim_silence(x, sr, threshold_dbfs=-45.0, pad_ms=50.0)
    dur = y.size / sr
    assert 1.05 <= dur <= 1.16
    assert abs(float(np.max(np.abs(y))) - 0.4) < 0.02


def test_fade_zeros_endpoints_and_keeps_middle():
    y = fade(np.ones(4410, dtype=np.float32), 44100, ms=10.0)
    assert abs(float(y[0])) < 1e-6
    assert abs(float(y[-1])) < 1e-6
    assert float(y[2205]) == 1.0


def test_signal_stats_on_sine():
    sr = 44100
    x = tone(sr, 1.0, amp=0.5)
    st = signal_stats(x, sr)
    assert abs(st["duration_s"] - 1.0) < 1e-6
    assert abs(st["rms_dbfs"] - (-9.03)) < 0.1
    assert abs(st["peak_dbfs"] - (-6.02)) < 0.1
    assert st["clipped_fraction"] == 0.0
    assert st["silence_ratio"] == 0.0


def test_energy_stats_nonzero_for_modulated_amplitude():
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    env = 0.1 + 0.3 * (t > 0.5)
    x = (env * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    st = energy_stats(x, sr)
    assert st["energy_std_db"] > 1.0
    assert st["energy_p10_p90_db"] > 3.0


def test_normalize_peak_reaches_target():
    y = normalize_peak(tone(44100, 0.2, amp=0.01), target_dbfs=-1.0)
    assert abs(db(peak(y)) - (-1.0)) < 0.01
    zero = normalize_peak(np.zeros(100, dtype=np.float32))
    assert float(np.max(np.abs(zero))) == 0.0


def test_save_flac_atomic_is_16bit_44k_and_leaves_no_part(tmp_path):
    x = tone(44100, 0.5, amp=0.4)
    out = tmp_path / "sub" / "clip.flac"
    save_flac_atomic(out, x, 44100, subtype="PCM_16")
    info = sf.info(str(out))
    assert info.samplerate == 44100
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert info.frames == x.size
    assert list(out.parent.glob("*.part")) == []
    y, fs = load_audio(str(out), sr=None)
    assert fs == 44100
    assert math.isclose(float(np.max(np.abs(y))), float(np.max(np.abs(x))), abs_tol=1e-3)
