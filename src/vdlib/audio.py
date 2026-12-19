"""Audio helpers: I/O, resampling, trimming, stats, optional F0."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

_EPS = 1e-12


def db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), _EPS))


def undb(d: float) -> float:
    return 10.0 ** (d / 20.0)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def load_audio(path: str, sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32. Optionally resample to ``sr``."""
    import soundfile as sf

    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr is not None and fs != sr:
        x = resample(x, fs, sr)
        fs = sr
    return x.astype(np.float32, copy=False), int(fs)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High-quality rational resample using scipy (polyphase FIR)."""
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32, copy=False)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out // g), int(sr_in // g)
    y = resample_poly(x.astype(np.float64), up, down)
    return y.astype(np.float32)


def write_flac(path: str, x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    import soundfile as sf

    y = np.clip(x, -1.0, 1.0).astype(np.float32)
    sf.write(path, y, sr, format="FLAC", subtype=subtype)


def save_flac_atomic(path: str | os.PathLike[str], x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    """Write mono FLAC to ``path`` via a temporary file and atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        write_flac(str(tmp), x, sr, subtype=subtype)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_wav(path: str, x: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    import soundfile as sf

    y = np.clip(x, -1.0, 1.0).astype(np.float32)
    sf.write(path, y, sr, format="WAV", subtype=subtype)


def normalize_peak(x: np.ndarray, target_dbfs: float = -1.0) -> np.ndarray:
    p = peak(x)
    if p <= _EPS:
        return x
    return (x * (undb(target_dbfs) / p)).astype(np.float32)


def fade(x: np.ndarray, sr: int, ms: float = 10.0) -> np.ndarray:
    """Cosine fade-in/out to avoid clicks after trimming."""
    n = int(sr * ms / 1000.0)
    if n <= 1 or x.size < 2 * n:
        return x
    y = x.copy()
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32))
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def _frame_rms_db(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> np.ndarray:
    n = max(1, int(sr * frame_ms / 1000.0))
    usable = (x.size // n) * n
    if usable == 0:
        return np.array([db(rms(x))], dtype=np.float64)
    frames = x[:usable].reshape(-1, n).astype(np.float64)
    r = np.sqrt(np.mean(frames * frames, axis=1))
    return 20.0 * np.log10(np.maximum(r, _EPS))


def find_speech_bounds(x: np.ndarray, sr: int, threshold_dbfs: float = -45.0,
                       frame_ms: float = 20.0) -> tuple[int, int]:
    """Return (start, end) sample indices of speech-like frames, or (0, len)."""
    n = max(1, int(sr * frame_ms / 1000.0))
    if x.size < n:
        return 0, x.size
    r = _frame_rms_db(x, sr, frame_ms)
    active = np.flatnonzero(r > threshold_dbfs)
    if active.size == 0:
        return 0, x.size
    start = int(active[0] * n)
    end = int(min(x.size, (active[-1] + 1) * n))
    return start, end


def trim_silence(x: np.ndarray, sr: int, threshold_dbfs: float = -45.0,
                 pad_ms: float = 50.0, frame_ms: float = 20.0) -> np.ndarray:
    start, end = find_speech_bounds(x, sr, threshold_dbfs, frame_ms)
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, start - pad)
    end = min(x.size, end + pad)
    return x[start:end].copy() if end > start else x.copy()


def signal_stats(x: np.ndarray, sr: int, silence_dbfs: float = -45.0,
                 frame_ms: float = 20.0) -> dict[str, Any]:
    n = max(1, int(sr * frame_ms / 1000.0))
    if x.size >= n:
        usable = (x.size // n) * n
        frames = x[:usable].reshape(-1, n).astype(np.float64)
        r = np.sqrt(np.mean(frames * frames, axis=1))
        silence_ratio = float(np.mean(r < undb(silence_dbfs)))
    else:
        silence_ratio = 1.0 if rms(x) < undb(silence_dbfs) else 0.0
    clipped = float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0
    return {
        "duration_s": round(x.size / sr, 4) if sr else 0.0,
        "rms_dbfs": round(db(rms(x)), 2),
        "peak_dbfs": round(db(peak(x)), 2),
        "clipped_fraction": round(clipped, 6),
        "silence_ratio": round(silence_ratio, 4),
    }


def _f0_frames(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0,
               silence_dbfs: float = -45.0, frame_length: int = 1024,
               hop: int = 160) -> dict[str, np.ndarray] | None:
    """YIN F0 + per-frame RMS energy at 16 kHz, or None if unavailable."""
    try:
        import librosa
    except Exception:
        return None
    if x.size < sr * 0.2:
        return None
    y = resample(x, sr, 16000).astype(np.float32) if sr != 16000 else x.astype(np.float32)
    try:
        f0 = librosa.yin(
            y, fmin=fmin, fmax=fmax, sr=16000,
            frame_length=frame_length, hop_length=hop, center=True,
        )
        frame_rms = librosa.feature.rms(
            y=y, frame_length=frame_length, hop_length=hop, center=True
        )[0]
    except Exception:
        return None
    n = min(f0.size, frame_rms.size)
    if n < 5:
        return None
    energy_db = 20.0 * np.log10(np.maximum(frame_rms[:n], _EPS))
    f0 = f0[:n]
    voiced = np.isfinite(f0) & (f0 >= fmin) & (f0 <= fmax) & (energy_db > silence_dbfs)
    return {
        "f0_hz": np.nan_to_num(f0, nan=0.0),
        "voiced": voiced,
        "energy_db": energy_db,
        "hop_s": np.array(hop / 16000.0, dtype=np.float64),
    }


def f0_stats(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0,
             silence_dbfs: float = -45.0) -> dict[str, float] | None:
    """Median / spread / range of F0 over voiced frames (YIN via librosa, 16 kHz).

    Requires librosa (optional, Kaggle only). Returns None if unavailable or
    if too few voiced frames are found. The F0 estimate is descriptive
    (expressiveness coverage), not a precise pitch tracker.
    """
    frames = _f0_frames(x, sr, fmin, fmax, silence_dbfs)
    if frames is None:
        return None
    v = frames["f0_hz"][frames["voiced"]]
    if v.size < 5:
        return None
    med = float(np.median(v))
    st = 12.0 * np.log2(v / med)
    p10, p90 = (float(q) for q in np.percentile(v, [10, 90]))
    return {
        "f0_median_hz": round(med, 2),
        "f0_std_st": round(float(np.std(st)), 3),
        "f0_range_st": round(float(12.0 * np.log2(max(p90, _EPS) / max(p10, _EPS))), 3),
        "f0_p10_hz": round(p10, 2),
        "f0_p90_hz": round(p90, 2),
        "voiced_fraction": round(float(np.mean(frames["voiced"])), 4),
    }


def f0_contour(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 500.0,
               silence_dbfs: float = -45.0) -> dict[str, np.ndarray] | None:
    """Frame-level F0 (Hz, unvoiced = 0) and energy (dB) for later analysis."""
    frames = _f0_frames(x, sr, fmin, fmax, silence_dbfs)
    if frames is None:
        return None
    return {
        "f0_hz": frames["f0_hz"].astype(np.float16),
        "f0_voiced": frames["voiced"].astype(np.uint8),
        "energy_db": frames["energy_db"].astype(np.float16),
        "hop_s": np.float32(frames["hop_s"]),
        "sample_rate": np.int32(16000),
    }


def energy_contour(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> dict[str, np.ndarray]:
    """Frame-level RMS energy (dB) at the original sample rate."""
    return {
        "energy_db": _frame_rms_db(x, sr, frame_ms).astype(np.float16),
        "hop_s": np.float32(frame_ms / 1000.0),
        "sample_rate": np.int32(sr),
    }


def save_npz_atomic(path: str | os.PathLike[str], **arrays: np.ndarray) -> None:
    """Write compressed arrays to ``path`` via a temporary file and atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def energy_stats(x: np.ndarray, sr: int, frame_ms: float = 20.0, silence_dbfs: float = -45.0) -> dict[str, float]:
    """Dynamic-range stats over active (non-silent) 20 ms frames."""
    n = max(1, int(sr * frame_ms / 1000.0))
    usable = (x.size // n) * n
    if usable == 0:
        return {"energy_std_db": 0.0, "energy_p10_p90_db": 0.0}
    frames = x[:usable].reshape(-1, n).astype(np.float64)
    r = np.sqrt(np.mean(frames * frames, axis=1))
    active = r[r > undb(silence_dbfs)]
    if active.size < 3:
        return {"energy_std_db": 0.0, "energy_p10_p90_db": 0.0}
    d = 20.0 * np.log10(active)
    p10, p90 = np.percentile(d, [10, 90])
    return {
        "energy_std_db": round(float(np.std(d)), 2),
        "energy_p10_p90_db": round(float(p90 - p10), 2),
    }


def video_duration_text(seconds: float) -> str:
    seconds = float(seconds)
    return f"{seconds / 3600.0:.2f} h ({seconds / 60.0:.1f} min)"
