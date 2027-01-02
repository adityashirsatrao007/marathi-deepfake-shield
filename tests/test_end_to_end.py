"""The real encoder and the shipped probe, through the real API. Run with -m model."""
import io

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from api.app import ROOT, create_app
from src.audio_utils import TARGET_SR, load_audio
from src.augment import phone_call

pytestmark = pytest.mark.model
SAMPLES = ROOT / "data" / "eval" / "sample"


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def verdict(client, wave):
    buf = io.BytesIO()
    sf.write(buf, wave, TARGET_SR, format="WAV")
    return client.post("/score", files={"file": ("clip.wav", buf.getvalue())}).json()["verdict"]


@pytest.mark.parametrize("channel", [lambda w: w, phone_call], ids=["clean", "phone"])
@pytest.mark.parametrize("clip", sorted(SAMPLES.glob("*/*.wav")), ids=lambda p: p.stem)
def test_sample_clips(client, clip, channel):
    got = verdict(client, channel(load_audio(clip)))
    assert (got == "PASS") == (clip.parent.name == "real")
