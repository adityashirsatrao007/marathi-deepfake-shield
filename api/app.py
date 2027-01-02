"""Real-time deepfake scoring service.

POST /score    multipart audio upload -> per-window scores and an overall verdict
WS   /stream   raw 16-bit PCM frames  -> a running verdict about once a second
GET  /health   device and model information

The detector is loaded once at startup: frozen XLS-R encoder + models/probe.npz.
"""
from __future__ import annotations

import asyncio
import io
import os
import secrets
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.audio_utils import CHUNK_SEC, SILENCE_RMS, TARGET_SR, load_audio, resample
from src.detector import Detector

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "api" / "static"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_AUDIO_SEC = 15 * 60  # a small compressed file can decode to hours of audio
STREAM_HOP_SEC = 1.0
SAMPLE_DIRS = {
    "real": ["data/eval/sample/real", "data/corpus/test/real_fleurs"],
    "fake": ["data/eval/sample/fake", "data/corpus/test/fake_mms_mar", "data/corpus/test/fake_freevc"],
}


def _authorized(conn: Request | WebSocket) -> bool:
    """Set MDS_TOKEN to require a bearer token on /score and /stream.

    Browsers cannot set headers on a websocket, so /stream also accepts ?token=.
    """
    expected = os.environ.get("MDS_TOKEN")
    if not expected:
        return True
    given = conn.headers.get("authorization", "").removeprefix("Bearer ")
    if not given and isinstance(conn, WebSocket):
        given = conn.query_params.get("token", "")
    return secrets.compare_digest(given.encode(), expected.encode())


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _sample_files() -> dict[str, dict[str, Path]]:
    return {
        label: {
            p.relative_to(ROOT).as_posix(): p
            for d in dirs for p in sorted((ROOT / d).glob("*.wav"))[:40]
        }
        for label, dirs in SAMPLE_DIRS.items()
    }


def create_app(load_detector: Callable[[], Detector] = Detector.load) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.detector = await asyncio.to_thread(load_detector)
        yield

    app = FastAPI(title="Marathi Deepfake Shield", version="0.3.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        detector = app.state.detector
        return {
            "status": "ok",
            "device": str(detector.encoder.device),
            "model": "facebook/wav2vec2-xls-r-300m",
            "probe": "logistic-regression",
            "layer": detector.probe.layer,
            "thresholds": {"flag": detector.probe.flag, "block": detector.probe.block},
        }

    @app.get("/files")
    def list_files():
        """Clips the dashboard offers for one-click scoring."""
        return {label: [f"/audio/{p}" for p in files] for label, files in _sample_files().items()}

    @app.get("/audio/{path:path}")
    def audio_file(path: str):
        # Only clips that /files lists. The path is never joined to the filesystem.
        for files in _sample_files().values():
            if path in files:
                return FileResponse(files[path], media_type="audio/wav")
        return _error("not found", 404)

    # A plain `def`: FastAPI runs it in a worker thread, so inference does not
    # block /health or open streams.
    @app.post("/score")
    def score(request: Request, file: UploadFile = File(...)):
        if not _authorized(request):
            return _error("unauthorized", 401)
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if not raw or len(raw) > MAX_UPLOAD_BYTES:
            return _error("empty or >50MB file", 400)
        try:
            info = sf.info(io.BytesIO(raw))
            if info.frames / info.samplerate > MAX_AUDIO_SEC:
                return _error(f"audio longer than {MAX_AUDIO_SEC // 60} minutes", 400)
            wave = load_audio(raw)
        except (sf.LibsndfileError, ValueError):
            return _error("could not read this as audio (supported: wav, mp3, flac, ogg)", 400)
        if len(wave) < TARGET_SR:
            return _error("audio shorter than 1s", 400)

        result = app.state.detector.score_audio(wave)
        if not result.chunks:
            return _error("the audio is silent, nothing to score", 400)
        return {
            "file": file.filename,
            "duration_sec": round(len(wave) / TARGET_SR, 2),
            "n_chunks": len(result.chunks),
            "mean_score": result.mean_score,
            "max_score": result.max_score,
            "verdict": result.verdict,
            "chunks": [c.__dict__ for c in result.chunks],
        }

    @app.websocket("/stream")
    async def stream(ws: WebSocket):
        """Score live audio. Binary frames of mono PCM16; `?sample_rate=` defaults to 16000.

        Replies BUFFERING until 3 s have arrived, then scores the latest 3 s about
        once a second. If inference is slower than that, windows are skipped rather
        than queued, so the verdict never falls behind the audio.
        """
        if not _authorized(ws):
            await ws.close(code=1008)
            return
        try:
            rate = int(ws.query_params.get("sample_rate", TARGET_SR))
        except ValueError:
            rate = 0
        if not 8000 <= rate <= 96000:
            await ws.close(code=1008)
            return
        await ws.accept()

        detector: Detector = app.state.detector
        window, hop = int(rate * CHUNK_SEC), int(rate * STREAM_HOP_SEC)
        buf = np.zeros(0, dtype=np.float32)
        unscored = hop
        scoring: asyncio.Task | None = None

        async def score_window(audio: np.ndarray) -> None:
            if float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
                await ws.send_json({"verdict": "SILENCE", "window_sec": CHUNK_SEC})
                return
            s = float((await asyncio.to_thread(detector.score_chunks, [resample(audio, rate)]))[0])
            await ws.send_json({
                "verdict": detector.probe.verdict(s), "spoof_score": round(s, 4), "window_sec": CHUNK_SEC})

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if not data or len(data) % 2:
                    await ws.send_json({"error": "expected a non-empty binary frame of 16-bit PCM"})
                    continue
                frame = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                buf = np.concatenate([buf, frame])[-window:]
                unscored += len(frame)
                if len(buf) < window:
                    await ws.send_json({"verdict": "BUFFERING", "buffered_sec": round(len(buf) / rate, 1)})
                elif unscored >= hop and (scoring is None or scoring.done()):
                    unscored = 0
                    scoring = asyncio.create_task(score_window(buf))
        except WebSocketDisconnect:
            pass
        finally:
            if scoring is not None:
                scoring.cancel()
                await asyncio.gather(scoring, return_exceptions=True)

    return app


app = create_app()
