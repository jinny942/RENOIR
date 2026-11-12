"""Shared black-vapor alpha measurement and full-window Hann PSD.

This preserves the historical single-segment Welch settings. It is not a
replacement for other periodogram/Welch conventions in the spectral tools.
The integral deliberately preserves trapezoidal integration, not a bin sum.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from scipy import signal

def alpha_from_png(path: Path) -> float:
    arr = np.asarray(Image.open(path).convert("L"))
    return float((arr < 128).mean())

def full_window_hann_psd(alpha: np.ndarray, fs: float = 1000.0) -> tuple[np.ndarray, np.ndarray]:
    nperseg = len(alpha)
    return signal.welch(
        alpha,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        return_onesided=True,
    )

def integrate_psd(f_hz: np.ndarray, s_alpha: np.ndarray) -> float:
    if len(f_hz) < 2:
        return 0.0
    return float(np.trapz(s_alpha, f_hz))
