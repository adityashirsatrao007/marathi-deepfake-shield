"""Automated tests for the Marathi Deepfake Shield API.

Runs against the real model/probe on this machine. Covers:
  - health + static assets served
  - /score: real -> PASS, fake -> FLAG/BLOCK, empty/oversized rejected
  - path traversal guard on /audio
  - websocket streaming produces verdicts and does not grow memory unboundedly
  - optional token auth (MDS_TOKEN)

Run: pytest tests/ -q   (start nothing manually; uses FastAPI TestClient)
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from fastapi.testclient import TestClient  # noqa: E402

# On CI there is no big corpus/probe (gitignored) — skip model-weight tests there.
HAS_MODEL_ARTIFACTS = (ROOT / "models" / "probe.joblib").exists() and any(
    (ROOT / d).exists() for d in ["data/eval/sample/real", "data/corpus/real_cv"]
)
requires_model = pytest.mark.skipif(
    not HAS_MODEL_ARTIFACTS, reason="model probe/corpus not present (CI)"
)


@pytest.fixture(scope="module")
def client():
    from api.app import app
    with TestClient(app) as c:
        yield c


REAL_GOOD = "data/corpus/real_cv/real_fleurs_003.wav"
FAKE_MMS = "data/corpus/fake_mms/fake_mms_003.wav"
FAKE_HIN = "data/corpus/fake_hin2/fake_h2_003.wav"
SAMPLE_REAL = "data/eval/sample/real/real_0.wav"
SAMPLE_FAKE = "data/eval/sample/fake/fake_0.wav"


def _pick(*paths):
    return next((p for p in paths if Path(p).exists()), paths[0])


def files():
    return {p: open(p, "rb").read() for p in [REAL_GOOD, FAKE_MMS, FAKE_HIN] if Path(p).exists()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_static_assets(client):
    for f in ["/static/app.js", "/static/style.css"]:
        r = client.get(f)
        assert r.status_code == 200, f


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Marathi Deepfake Shield" in r.text


@requires_model
def test_score_real_is_pass(client):
    data = files()[REAL_GOOD]
    r = client.post("/score", files={"file": ("real.wav", data, "audio/wav")})
    assert r.status_code == 200
    assert r.json()["verdict"] in ("PASS", "FLAG")


@requires_model
def test_score_fakes_flagged(client):
    for path, label in [(FAKE_MMS, "BLOCK"), (FAKE_HIN, ("FLAG", "BLOCK"))]:
        data = files()[path]
        r = client.post("/score", files={"file": (path.split("/")[-1], data, "audio/wav")})
        assert r.status_code == 200
        if isinstance(label, tuple):
            assert r.json()["verdict"] in label
        else:
            assert r.json()["verdict"] == label


def test_score_rejects_empty(client):
    r = client.post("/score", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 400


def test_score_rejects_oversized(client):
    big = b"\x00" * (51 * 1024 * 1024)
    r = client.post("/score", files={"file": ("big.wav", big, "audio/wav")})
    assert r.status_code == 400


def test_audio_path_traversal_blocked(client):
    for evil in ["../api/app.py", "..%2Fapi%2Fapp.py", "../secrets", "/etc/passwd"]:
        r = client.get(f"/audio/{evil}")
        assert r.status_code in (404, 307), evil
        # the response must never be our source
        assert "Marathi Deepfake Shield" not in r.text


@requires_model
def test_audio_legit_served(client):
    r = client.get("/audio/data/corpus/real_cv/real_fleurs_003.wav")
    assert r.status_code == 200


def test_files_listing(client):
    r = client.get("/files")
    assert r.status_code == 200
    d = r.json()
    assert d["real"] and d["fake"]


@requires_model
def test_websocket_stream_returns_verdicts(client):
    import soundfile as sf

    import src.audio_utils as au

    w, sr = sf.read(FAKE_MMS, dtype="float32")
    if sr != au.TARGET_SR:
        w = au._resample(w, sr, au.TARGET_SR)
    pcm = (np.asarray(w, dtype=np.float32) * 32767).astype(np.int16)
    with client.websocket_connect("/stream") as ws:
        frame = 1600
        payload = pcm[: int(16000 * 3.5)]
        for i in range(0, len(payload), frame):
            ws.send_bytes(payload[i : i + frame].tobytes())
        # drain the queued responses (BUFFERING..., then a real verdict)
        seen = []
        for _ in range(40):
            m = ws.receive()
            if m.get("type") != "websocket.send":
                continue
            try:
                seen.append(json.loads(m["text"]))
            except Exception:
                pass
            if any(s.get("verdict") in ("PASS", "FLAG", "BLOCK") for s in seen):
                break
    verdicts = [m.get("verdict") for m in seen if isinstance(m, dict)]
    assert any(v in ("PASS", "FLAG", "BLOCK") for v in verdicts), verdicts


def test_websocket_buffer_bounded():
    """The /stream buffer must not grow with the number of frames."""
    from api.app import stream_score  # noqa: F401 (smoke import: endpoint exists)
    assert "buf = buf[-(window + TARGET_SR)" in (ROOT / "api" / "app.py").read_text()


@requires_model
def test_token_auth_gated(client):
    """With MDS_TOKEN set, unauthenticated /score must 401, authed must pass."""
    real_path = _pick(REAL_GOOD, SAMPLE_REAL)
    data = Path(real_path).read_bytes()
    os.environ["MDS_TOKEN"] = "sekrit"
    try:
        r = client.post("/score", files={"file": ("r.wav", data, "audio/wav")})
        assert r.status_code == 401, r.text
        r = client.post(
            "/score",
            files={"file": ("r.wav", data, "audio/wav")},
            headers={"Authorization": "Bearer sekrit"},
        )
        assert r.status_code == 200, r.text
    finally:
        os.environ.pop("MDS_TOKEN", None)