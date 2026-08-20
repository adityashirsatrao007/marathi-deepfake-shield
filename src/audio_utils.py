"""Utility: audio loading, resampling, VAD-lite, chunking for the scoring pipeline.

Buffers streaming audio from a mic / VoIP / file and emits fixed-size chunks.
Used by both the baseline demo and the FastAPI scoring service.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import torch

TARGET_SR = 16_000  # wav2vec2/xlsr native sampling rate
CHUNK_SEC = 3.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SEC)


def load_audio(path: str, sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Load a file and resample to `sr`. Returns (mono float32 [-1,1], sr)."""
    data, orig_sr = sf.read(path, dtype="float32", always_2d=True)
    data = data[:, 0]  # mono
    if orig_sr != sr:
        data = _resample(data, orig_sr, sr)
    return data.astype(np.float32), sr


def _resample(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return data
    t = torch.from_numpy(data).unsqueeze(0)
    t = torch.nn.functional.interpolate(
        t[None, :], scale_factor=target_sr / orig_sr, mode="linear", align_corners=False
    )
    return t.squeeze().numpy().astype(np.float32)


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

    def finalize(self, flag_thresh: float = 0.5, block_thresh: float = 0.7) -> "CallVerdict":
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


def bytes_to_audio(buf: bytes, sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    with io.BytesIO(buf) as f:
        data, orig_sr = sf.read(f, dtype="float32")
    if orig_sr != sr:
        data = _resample(data, orig_sr, sr)
    return np.asarray(data, dtype=np.float32), sr