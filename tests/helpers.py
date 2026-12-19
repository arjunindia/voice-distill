from __future__ import annotations

import numpy as np


def tone(sr: int, seconds: float, freq: float = 220.0, amp: float = 0.4) -> np.ndarray:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def silence(sr: int, seconds: float) -> np.ndarray:
    return np.zeros(int(round(sr * seconds)), dtype=np.float32)
