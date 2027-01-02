"""Audio loading, resampling and windowing, shared by training, evaluation and the API."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16_000  # wav2vec2/xlsr native sampling rate
CHUNK_SEC = 3.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SEC)
SILENCE_RMS = 1e-3  # windows quieter than this carry no speech to judge


def resample(wave: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Polyphase resampling. The low-pass filter matters: without it, everything above
    8 kHz in a 44.1 or 48 kHz recording folds back into the speech band."""
    if orig_sr == target_sr:
        return wave
    g = gcd(orig_sr, target_sr)
    return resample_poly(wave, target_sr // g, orig_sr // g).astype(np.float32)


def load_audio(source: str | Path | bytes) -> np.ndarray:
    """Decode a file path or the raw bytes of an audio file to 16 kHz mono float32."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    data, sr = sf.read(source, dtype="float32", always_2d=True)
    return resample(data.mean(axis=1), sr)


def split_chunks(
    audio: np.ndarray, chunk_samples: int = CHUNK_SAMPLES
) -> list[np.ndarray]:
    """Slice audio into overlapping-safe fixed chunks (right-padded last chunk)."""
    n = len(audio)
    if n == 0:
        return []
    n_chunks = int(np.ceil(n / chunk_samples))
    chunks = []
    for i in range(n_chunks):
        lo = i * chunk_samples
        hi = min(lo + chunk_samples, n)
        chunk = audio[lo:hi]
        if len(chunk) < chunk_samples:  # pad
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
        chunks.append(chunk)
    return chunks


def speech_chunks(audio: np.ndarray) -> list[tuple[int, np.ndarray, float]]:
    """(window index, padded window, seconds of audio in it), skipping silent windows."""
    return [
        (i, c, min(len(audio) - i * CHUNK_SAMPLES, CHUNK_SAMPLES) / TARGET_SR)
        for i, c in enumerate(split_chunks(audio))
        if float(np.sqrt((c**2).mean())) >= SILENCE_RMS
    ]


@dataclass
class ScoredChunk:
    index: int
    start_sec: float
    end_sec: float
    spoof_score: float  # 0 = real, 1 = deepfake/AI
    verdict: str  # PASS | FLAG | BLOCK


@dataclass
class CallVerdict:
    chunks: list[ScoredChunk] = field(default_factory=list)
    mean_score: float = 0.0
    max_score: float = 0.0
    verdict: str = "PASS"

    def finalize(self, flag_thresh: float = 0.5, block_thresh: float = 0.7) -> CallVerdict:
        if self.chunks:
            self.mean_score = float(np.mean([c.spoof_score for c in self.chunks]))
            self.max_score = float(np.max([c.spoof_score for c in self.chunks]))
        # A call is BLOCKED if any chunk is strongly spoofed, FLAGGED if mean or max
        # exceeds a softer threshold.
        if self.max_score >= block_thresh:
            self.verdict = "BLOCK"
        elif self.mean_score >= flag_thresh:
            self.verdict = "FLAG"
        else:
            self.verdict = "PASS"
        return self
