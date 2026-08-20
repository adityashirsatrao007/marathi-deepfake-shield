"""Real-time spoof scoring service.

POST /score   multipart file upload  -> CallVerdict (per-chunk + aggregate)
GET  /health                         -> {status, device, model}

Loads the corrected pipeline at startup:
  frozen XLSR-300M encoder + a trained logistic probe head.
The probe is persisted to `models/probe.joblib`; if absent, it is trained from
the mini-corpus under data/eval/sample so the API works out of the box.

(NOTE: the earlier DavidCombei checkpoint was discarded — it outputs a constant
0.905 for every input, i.e. it is not a functional anti-spoof model.)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from joblib import load as jload
from sklearn.linear_model import LogisticRegression
from transformers import AutoFeatureExtractor

from src.audio_utils import (
    bytes_to_audio,
    split_chunks,
    CallVerdict,
    ScoredChunk,
    TARGET_SR,
)
from src.baseline import build_minicorpus, embed_all
from src.scorer import FrozenEncoder, ENCODER_CKPT

ROOT = Path(__file__).resolve().parents[1]
MONITOR = dict(model=ENCODER_CKPT, probe="logistic-regression")

app = FastAPI(title="Marathi Deepfake Shield", version="0.2.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "api" / "static")), name="static")

# Optional token auth: set MDS_TOKEN to require `Authorization: Bearer <token>`
# on /score. No-op when unset, so local demo stays frictionless but a public
# deploy can lock down. Read per-request so rotation/CI can change it live.
def _authorized(r):
    token = os.environ.get("MDS_TOKEN")
    if not token:
        return True
    return r.headers.get("authorization") == f"Bearer {token}"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_pipeline():
    fe = AutoFeatureExtractor.from_pretrained(ENCODER_CKPT)
    encoder = FrozenEncoder(ENCODER_CKPT)

    probe_path = ROOT / "models" / "probe.joblib"
    if probe_path.exists():
        probe = jload(str(probe_path))
        print(f"[api] loaded probe from {probe_path}")
    else:
        sample_dir = ROOT / "data" / "eval" / "sample"
        real = sorted(str(p) for p in (sample_dir / "real").glob("*.wav"))
        fake = sorted(str(p) for p in (sample_dir / "fake").glob("*.wav"))
        assert real and fake, (
            "No data/eval/sample corpus found and no trained probe present. "
            "Run `python -m src.run_demo --out data/eval/sample` first."
        )
        waves, labels = build_minicorpus(real, fake, augs_per_clip=6)
        embs = embed_all(encoder, fe, waves)
        probe = LogisticRegression(max_iter=1000, C=1.0).fit(embs, labels)
        print(f"[api] trained probe on {len(waves)} embedded clips ({len(real)} real, {len(fake)} fake)")
    return fe, encoder, probe


fe, encoder, probe = _build_pipeline()


def _score_wave(wave: np.ndarray) -> float:
    emb = embed_all(encoder, fe, [wave])[0]
    return float(probe.predict_proba([emb])[0][1])  # p(class 1 = deepfake)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "model": MONITOR["model"], "probe": MONITOR["probe"]}


@app.get("/")
def index():
    return FileResponse(str(ROOT / "api" / "static" / "index.html"))


@app.get("/files")
def list_files():
    """Corpus audio for quick demo picks from the UI."""
    out = {"real": [], "fake": []}
    for d in ["data/eval/sample/real", "data/corpus/real_cv", "data/corpus/real_fleurs2"]:
        p = ROOT / d
        if p.exists():
            out["real"].extend(
                f"/audio/{d}/" + f.name for f in sorted(p.glob("*.wav"))[:40]
            )
    for d in ["data/eval/sample/fake", "data/corpus/fake_mms", "data/corpus/fake_hin2"]:
        p = ROOT / d
        if p.exists():
            out["fake"].extend(
                f"/audio/{d}/" + f.name for f in sorted(p.glob("*.wav"))[:40]
            )
    return out


@app.get("/audio/{path:path}")
def audio_file(path: str):
    full = (ROOT / path).resolve()
    if full.is_relative_to(ROOT) and full.exists():
        return FileResponse(str(full), media_type="audio/wav")
    return JSONResponse({"error": "not found"}, status_code=404)


@app.post("/score")
async def score(request: Request, file: UploadFile = File(...)):
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    raw = await file.read()
    if len(raw) == 0 or len(raw) > 50 * 1024 * 1024:
        return JSONResponse({"error": "empty or >50MB file"}, status_code=400)

    wave, _ = bytes_to_audio(raw)
    if len(wave) < TARGET_SR:
        return JSONResponse({"error": "audio shorter than 1s"}, status_code=400)

    chunks = split_chunks(wave)
    scored: list[ScoredChunk] = []
    for i, ch in enumerate(chunks):
        # skip silent/padded tails so the model sees speech-only chunks (matches training)
        if float(np.sqrt((ch**2).mean())) < 1e-3:
            continue
        s = _score_wave(ch)
        scored.append(
            ScoredChunk(
                index=i,
                start_sec=round(i * 3.0, 2),
                end_sec=round((i + 1) * 3.0, 2),
                spoof_score=round(s, 4),
                verdict="BLOCK" if s >= 0.7 else ("FLAG" if s >= 0.5 else "PASS"),
            )
        )

    verdict = CallVerdict(chunks=scored).finalize()
    return {
        "file": file.filename,
        "duration_sec": round(len(wave) / TARGET_SR, 2),
        "n_chunks": len(scored),
        "mean_score": verdict.mean_score,
        "max_score": verdict.max_score,
        "verdict": verdict.verdict,
        "chunks": [c.__dict__ for c in scored],
    }


@app.websocket("/stream")
async def stream_score(ws: WebSocket):
    """Real-time scoring: client sends raw PCM16 (16kHz mono) chunks over the
    websocket; server scores every 3s window (sliding) and replies with the
    running verdict. An empty/binary final message closes the stream."""
    await ws.accept()
    buf = np.zeros(0, dtype=np.float32)
    window = TARGET_SR * 3
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes") or msg.get("text", "").encode("latin1")
            if not data:
                await ws.send_json({"error": "empty frame"})
                continue
            # decode int16 PCM or treat bytes as raw 16-bit samples
            if msg.get("text") is not None:
                arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
            else:
                arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            buf = np.concatenate([buf, arr])
            if len(buf) < window:
                await ws.send_json({"verdict": "BUFFERING", "buffered_sec": round(len(buf) / TARGET_SR, 1)})
                continue
            window_audio = buf[-window:]
            # bounded memory: keep only the current window (plus 1s slack) so an
            # always-on stream cannot grow RAM without bound.
            buf = buf[-(window + TARGET_SR):]
            score = _score_wave(window_audio)
            verdict = "BLOCK" if score >= 0.7 else ("FLAG" if score >= 0.5 else "PASS")
            await ws.send_json({"verdict": verdict, "spoof_score": round(score, 4), "window_sec": 3.0})
    except WebSocketDisconnect:
        pass
    except Exception as e:  # pragma: no cover
        try:
            await ws.send_json({"error": str(e)})
        except Exception:
            pass