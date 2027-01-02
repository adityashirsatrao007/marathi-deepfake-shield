"""Channel effects used to train for, and measure, robustness to phone audio and noise."""
from __future__ import annotations

import numpy as np

from src.audio_utils import TARGET_SR, resample


def phone_call(wave: np.ndarray) -> np.ndarray:
    """Narrowband telephone: 8 kHz sampling and 8-bit mu-law, as in G.711."""
    x = np.clip(resample(wave, TARGET_SR, 8000), -1, 1)
    mu = 255.0
    y = np.round((np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu) + 1) / 2 * mu) / mu * 2 - 1
    return resample((np.sign(y) * np.expm1(np.abs(y) * np.log1p(mu)) / mu).astype(np.float32), 8000)


def pink_noise(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add 1/f background noise at the given signal-to-noise ratio."""
    spectrum = np.fft.rfft(rng.standard_normal(len(wave)))
    noise = np.fft.irfft(spectrum / np.sqrt(np.arange(len(spectrum)) + 1.0), n=len(wave))
    noise *= np.sqrt(np.mean(wave**2) / np.mean(noise**2) / 10 ** (snr_db / 10))
    return (wave + noise).astype(np.float32)
