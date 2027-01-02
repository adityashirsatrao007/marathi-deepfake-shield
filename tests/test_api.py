import threading

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from api import app as app_module
from tests.conftest import FAKE_HZ, REAL_HZ, encode, tone


def test_health_and_dashboard(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "Marathi Deepfake Shield" in client.get("/").text
    for asset in ("app.js", "style.css"):
        assert client.get(f"/static/{asset}").status_code == 200


# --- /score ---

def test_real_passes_and_fake_blocks(post):
    assert post(encode(tone(REAL_HZ, 4))).json()["verdict"] == "PASS"
    assert post(encode(tone(FAKE_HZ, 4))).json()["verdict"] == "BLOCK"


def test_one_fake_window_blocks_the_file(post):
    body = post(encode(np.concatenate([tone(REAL_HZ, 6), tone(FAKE_HZ, 2)]))).json()
    assert [c["verdict"] for c in body["chunks"]] == ["PASS", "PASS", "BLOCK"]
    assert body["verdict"] == "BLOCK"
    assert body["chunks"][-1]["end_sec"] == body["duration_sec"] == 8.0


def test_stereo_upload_is_scored(post):
    stereo = np.stack([tone(FAKE_HZ, 4, sr=48_000)] * 2, axis=1)
    r = post(encode(stereo, 48_000))
    assert r.status_code == 200
    assert r.json()["duration_sec"] == 4.0
    assert r.json()["verdict"] == "BLOCK"


@pytest.mark.parametrize("data, message", [
    (b"", "empty"),
    (b"this is not audio" * 100, "could not read"),
    (encode(tone(REAL_HZ, 0.5)), "shorter than 1s"),
    (encode(np.zeros(64_000, dtype=np.float32)), "silent"),
], ids=["empty", "not-audio", "too-short", "silent"])
def test_unusable_uploads_get_a_clear_400(post, data, message):
    r = post(data)
    assert r.status_code == 400
    assert message in r.json()["error"]


def test_size_and_duration_limits(post, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1000)
    assert "50MB" in post(encode(tone(REAL_HZ, 2))).json()["error"]
    monkeypatch.undo()
    monkeypatch.setattr(app_module, "MAX_AUDIO_SEC", 3)
    assert "longer than" in post(encode(tone(REAL_HZ, 4))).json()["error"]


def test_health_answers_while_a_file_is_being_scored(client, detector):
    started, release = threading.Event(), threading.Event()
    embed = detector.encoder.embed

    def slow(chunks):
        started.set()
        assert release.wait(10)
        return embed(chunks)

    detector.encoder.embed = slow
    t = threading.Thread(target=lambda: client.post("/score", files={"file": ("a.wav", encode(tone(REAL_HZ, 3)))}))
    t.start()
    try:
        assert started.wait(10)
        assert client.get("/health").status_code == 200
        assert not release.is_set()
    finally:
        release.set()
        t.join()


# --- /files and /audio ---

def test_listed_samples_are_served(client):
    files = client.get("/files").json()
    assert files["real"] and files["fake"]
    for url in (files["real"][0], files["fake"][0]):
        r = client.get(url)
        assert r.status_code == 200
        assert r.content[:4] == b"RIFF"


@pytest.mark.parametrize("path", [
    "api/app.py", "README.md", ".git/config", "models/probe.npz", "../api/app.py",
    "..%2Fapi%2Fapp.py", "%2Fetc%2Fpasswd", "data/eval/sample/real/..%2F..%2F..%2F..%2FREADME.md",
])
def test_audio_serves_nothing_but_listed_clips(client, path):
    assert client.get(f"/audio/{path}").status_code == 404


# --- token auth ---

def test_token_protects_score_and_stream(client, post, monkeypatch):
    monkeypatch.setenv("MDS_TOKEN", "sekrit")
    clip = encode(tone(REAL_HZ, 2))
    assert post(clip).status_code == 401
    assert post(clip, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert post(clip, headers={"Authorization": "Bearer sekrit"}).status_code == 200

    for url in ("/stream", "/stream?token=wrong"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(url):
                pass
    with client.websocket_connect("/stream?token=sekrit") as ws:
        ws.send_bytes(b"\0\0")
        assert ws.receive_json()["verdict"] == "BUFFERING"


# --- /stream ---

def send(ws, wave, sr):
    pcm = (wave * 32767).astype("<i2")
    step = sr // 10
    for i in range(0, len(pcm), step):
        ws.send_bytes(pcm[i:i + step].tobytes())


def first_verdict(ws):
    while True:
        reply = ws.receive_json()
        if reply.get("verdict") != "BUFFERING":
            return reply


@pytest.mark.parametrize("sr", [16_000, 44_100, 48_000])
@pytest.mark.parametrize("hz, verdict", [(REAL_HZ, "PASS"), (FAKE_HZ, "BLOCK")])
def test_stream_scores_at_the_browser_sample_rate(client, sr, hz, verdict):
    # 2000 Hz captured at 48 kHz but read as 16 kHz would look like 667 Hz and pass.
    with client.websocket_connect(f"/stream?sample_rate={sr}") as ws:
        send(ws, tone(hz, 3, sr=sr), sr)
        assert first_verdict(ws)["verdict"] == verdict


def test_stream_scores_once_per_hop_not_once_per_frame(client, detector):
    calls = []
    embed = detector.encoder.embed
    detector.encoder.embed = lambda chunks: calls.append([len(c) for c in chunks]) or embed(chunks)
    with client.websocket_connect("/stream") as ws:
        send(ws, tone(REAL_HZ, 3), 16_000)
        first_verdict(ws)
        send(ws, tone(REAL_HZ, 0.9), 16_000)  # less than one hop: no new verdict
        ws.send_bytes(b"\0")  # an odd-length frame gets an error, in order
        assert "error" in ws.receive_json()
    assert calls == [[48_000]]


def test_stream_reports_silence(client):
    with client.websocket_connect("/stream") as ws:
        send(ws, np.zeros(48_000), 16_000)
        assert first_verdict(ws)["verdict"] == "SILENCE"


@pytest.mark.parametrize("rate", ["0", "abc", "999999999"])
def test_stream_rejects_bad_sample_rates(client, rate):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/stream?sample_rate={rate}"):
            pass
