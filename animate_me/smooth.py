"""One Euro filter for landmark and root smoothing.

The filter is the one described by Casiez, Roussel, and Vogel (CHI 2012).
It is a low-pass filter whose cutoff rises with speed, which is a good fit
for body landmarks: still joints stay steady, and fast swings are not lagged
as hard as a fixed average.
"""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff, freq: float):
    cutoff = np.maximum(np.asarray(cutoff, dtype=np.float64), 1e-4)
    tau = 1.0 / (2.0 * math.pi * cutoff)
    te = 1.0 / max(float(freq), 1e-3)
    return 1.0 / (1.0 + tau / te)


class OneEuroFilter:
    """Elementwise One Euro filter. ``x`` may be a scalar or any array shape."""

    def __init__(self, freq: float, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if freq <= 0:
            raise ValueError("freq must be positive")
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def __call__(self, value) -> np.ndarray:
        sample = np.asarray(value, dtype=np.float64)
        if self._x_prev is None:
            self._x_prev = sample.copy()
            self._dx_prev = np.zeros_like(sample)
            return sample.copy()
        dx = (sample - self._x_prev) * self.freq
        alpha_d = _alpha(self.d_cutoff, self.freq)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = _alpha(cutoff, self.freq)
        filtered = alpha * sample + (1.0 - alpha) * self._x_prev
        self._x_prev = filtered
        self._dx_prev = dx_hat
        return filtered


def smooth_sequence(data, fps: float, min_cutoff: float = 1.2, beta: float = 0.4, d_cutoff: float = 1.0):
    """Smooth a time series of shape ``(frames, ...)`` independently per element."""
    series = np.asarray(data, dtype=np.float64)
    if len(series) == 0:
        return series.copy()
    filt = OneEuroFilter(fps, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    out = np.empty_like(series)
    for index in range(len(series)):
        out[index] = filt(series[index])
    return out
