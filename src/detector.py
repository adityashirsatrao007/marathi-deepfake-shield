"""The detector: frozen XLS-R encoder plus a logistic probe stored in models/probe.npz."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.audio_utils import CHUNK_SEC, CallVerdict, ScoredChunk, speech_chunks

PROBE_PATH = Path(__file__).resolve().parents[1] / "models" / "probe.npz"


@dataclass(frozen=True)
class Probe:
    """Logistic regression weights. Plain arrays, so loading one cannot run code the way a pickle can."""

    coef: np.ndarray
    intercept: float
    layer: int
    flag: float
    block: float

    @classmethod
    def load(cls, path: Path = PROBE_PATH) -> Probe:
        with np.load(path, allow_pickle=False) as z:
            return cls(z["coef"], float(z["intercept"]), int(z["layer"]), float(z["flag"]), float(z["block"]))

    def save(self, path: Path = PROBE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, coef=self.coef.astype(np.float32), intercept=self.intercept,
                 layer=self.layer, flag=self.flag, block=self.block)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """p(deepfake) for each row."""
        return 1 / (1 + np.exp(-(embeddings @ self.coef + self.intercept)))

    def verdict(self, score: float) -> str:
        return "BLOCK" if score >= self.block else "FLAG" if score >= self.flag else "PASS"


class Detector:
    def __init__(self, probe: Probe, encoder, batch_size: int = 8):
        self.probe, self.encoder, self.batch_size = probe, encoder, batch_size

    @classmethod
    def load(cls, path: Path = PROBE_PATH) -> Detector:
        from src.encoder import Encoder

        probe = Probe.load(path)
        return cls(probe, Encoder(layer=probe.layer))

    def score_chunks(self, chunks: list[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.zeros(0)
        step = self.batch_size
        return np.concatenate([
            self.probe.predict(self.encoder.embed(chunks[i:i + step])) for i in range(0, len(chunks), step)
        ])

    def score_audio(self, wave: np.ndarray) -> CallVerdict:
        """Score every non-silent 3 s window. The result has no chunks if all of it was silent."""
        windows = speech_chunks(wave)
        scores = self.score_chunks([c for _, c, _ in windows])
        scored = [
            ScoredChunk(
                index=i,
                start_sec=round(i * CHUNK_SEC, 2),
                end_sec=round(i * CHUNK_SEC + sec, 2),
                spoof_score=round(float(s), 4),
                verdict=self.probe.verdict(s),
            )
            for (i, _, sec), s in zip(windows, scores, strict=True)
        ]
        return CallVerdict(chunks=scored).finalize(self.probe.flag, self.probe.block)
