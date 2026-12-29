# Marathi Deepfake Shield

Real-time anti-spoofing (deepfake voice detection) service for Marathi speech.
Detects AI-generated / voice-cloned audio in live calls and video-KYC flows.

Final-year major project. Encoder: frozen `facebook/wav2vec2-xls-r-300m`
(300M, multilingual) → mean-pooled 3s-chunk embeddings → balanced logistic
probe.

On held-out clips, 14 of 300 real recordings (4.7%) were wrongly flagged, and all
57 chunks from 30 fake clips were caught. Those fakes come from the same
text-to-speech model as some of the training fakes, so detection of other voice
engines is untested. Details are in `REPORT.md`.

## What's in the repo

```
src/        Python package (audio utils, encoder, baseline, demo runner)
api/        FastAPI service: /health /score /files /audio / + websocket /stream
            + self-contained web dashboard (api/static)
demo/       CLI streaming client (demonstrates the /stream websocket)
deploy/     Dockerfile + docker-compose
data/       corpus (real = FLEURS Marathi, fake = MMS-TTS Mar/Hin) — gitignored
models/     probe.joblib (trained logistic probe) — gitignored
REPORT.md   evaluation on held-out clips
```

## Quick start

Needs Python 3.12 and a one-time download of the encoder from Hugging Face.

```bash
git clone https://github.com/adityashirsatrao007/marathi-deepfake-shield.git
cd marathi-deepfake-shield
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" "torchaudio>=2.3"
pip install -r requirements.txt
python -m uvicorn api.app:app --port 8000
```

**This starts a demo model, not the evaluated one.** The trained probe
(`models/probe.joblib`) and the full corpus are not in the repository. Without
them, the API trains a small probe at startup on the 7 clips in
`data/eval/sample`. The results in `REPORT.md` come from the probe trained on the
full corpus.

With Docker:

```bash
docker build -t marathi-deepfake-shield -f deploy/Dockerfile .
docker run -p 8000:8000 marathi-deepfake-shield
```

## The web dashboard (UI)

Open **http://localhost:8000** in a browser.

- **File scoring**: pick a `.wav`/`.mp3`, or one-click from the built-in corpus
  dropdown → per-chunk score bars + verdict (PASS/FLAG/BLOCK).
- **Live microphone**: press *Start mic* → your mic is streamed over the
  `/stream` websocket in 3s sliding windows → live verdict + score history.
- Verdict history table keeps the last 8 results.

## API endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | dashboard |
| `/health` | GET | `{status, device, model}` |
| `/score` | POST | multipart `file` → per-chunk scores + verdict |
| `/stream` | WS | raw PCM16 (16kHz mono) frames → running verdict |
| `/files` | GET | corpus samples for the UI dropdown |
| `/audio/{path}` | GET | serves corpus audio (playback) |

Thresholds: **BLOCK ≥ 0.7, FLAG ≥ 0.5** (the equal-error threshold is about 0.55).

## Try it from the command line

With the API running:

```bash
curl -s localhost:8000/health
curl -s -F "file=@data/eval/sample/fake/fake_0.wav" localhost:8000/score

# stream a clip over the websocket
python -m demo.stream_client --file data/eval/sample/fake/fake_0.wav
```

The clips in `data/eval/sample/real` are not a reliable "real" reference. They
come from `Marathai.mp3`, which the fully trained probe scores at 0.75 to 0.86,
so that file may itself be synthetic. The evaluation uses FLEURS recordings instead.

## Rebuilding the probe from the corpus

The corpus has to be collected first, and this repository has no download script
for it. `REPORT.md` lists the sources: FLEURS `mr_in` for real speech, and
MMS-TTS Marathi and Hindi for fakes. Put the WAV files in the `data/corpus/`
folders named in `scripts/rebuild_probe.py`, then run:

```bash
python scripts/rebuild_probe.py    # writes models/probe.joblib
```

The script reads real speech from `data/corpus/real_cv` only. The probe in
`REPORT.md` also used the 150 FLEURS dev clips, so add
`data/corpus/real_fleurs2/dev-part` to `REAL_DIRS` to match it.

## Roadmap

1. ✓ Baseline + evaluation on held-out clips (chunk-level ACC 0.984, AUC 0.999; same TTS family as training) — done
2. ✓ First open Marathi corpus (FLEURS real + MMS-TTS fakes) — done
3. ✓ API + dashboard + live mic + streaming — done
4. Few-shot fine-tune of the head (AASIST-style) on the corpus
5. Second non-MMS fake engine (XTTS-v2 / Indic voice cloning) → open-set eval
6. Scale corpus to 50h+, latency < 500 ms p99, Docker/k8s + monitoring