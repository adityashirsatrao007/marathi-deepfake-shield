"""Most tests swap XLS-R for a stub, so they run in seconds without a download.

The stub "embeds" a window as its dominant frequency. Low tones pass and high tones
block, which makes sample-rate and windowing mistakes show up as wrong verdicts.
"""
from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from api.app import create_app
from src.audio_utils import TARGET_SR
from src.detector import Detector, Probe

REAL_HZ, FAKE_HZ = 200, 2000


class ToneEncoder:
    device = "stub"

    def embed(self, chunks):
        freqs = np.fft.rfftfreq(len(chunks[0]), 1 / TARGET_SR)
        return np.array([[freqs[np.abs(np.fft.rfft(c)).argmax()] / 1000] for c in chunks])


def tone(hz: float, sec: float, sr: int = TARGET_SR, level: float = 0.5) -> np.ndarray:
    return (level * np.sin(2 * np.pi * hz * np.arange(int(sec * sr)) / sr)).astype(np.float32)


def encode(wave: np.ndarray, sr: int = TARGET_SR, fmt: str = "WAV") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format=fmt)
    return buf.getvalue()


@pytest.fixture
def detector() -> Detector:
    # p = 0.5 at 1000 Hz
    return Detector(Probe(np.array([10.0]), -10.0, layer=24, flag=0.5, block=0.7), ToneEncoder())


@pytest.fixture
def client(detector, monkeypatch):
    monkeypatch.delenv("MDS_TOKEN", raising=False)
    with TestClient(create_app(lambda: detector)) as c:
        yield c


@pytest.fixture
def post(client):
    def _post(data: bytes, name: str = "clip.wav", **kwargs):
        return client.post("/score", files={"file": (name, data)}, **kwargs)
    return _post
