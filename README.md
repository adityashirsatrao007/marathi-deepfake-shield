# Marathi Deepfake Shield

Real-time anti-spoofing (deepfake voice detection) service for Marathi speech.
Detects AI-generated / voice-cloned audio in live calls and video-KYC flows.

Final-year major project. Encoder: frozen `facebook/wav2vec2-xls-r-300m`
(300M, multilingual) → mean-pooled 3s-chunk embeddings → balanced logistic
probe. Eval results: see `REPORT.md`.

## What's in the repo

```
src/        Python package (audio utils, encoder, baseline, demo runner)
api/        FastAPI service: /health /score /files /audio / + websocket /stream
            + self-contained web dashboard (api/static)
demo/       CLI streaming client (demonstrates the /stream websocket)
deploy/     Dockerfile + docker-compose
data/       corpus (real = FLEURS Marathi, fake = MMS-TTS Mar/Hin) — gitignored
models/     probe.joblib (trained logistic probe) — gitignored
REPORT.md   honest (hold-out) evaluation
```

## Quick start

```bash
source /home/aditya/venv/bin/activate
cd "/home/aditya/Documents/Default Project/marathi-deepfake-shield"

# 1) Demo pipeline on the sample (downloads the encoder on first run)
python -m src.run_demo --out data/eval/sample --no-download

# 2) Retrain the probe on the full corpus (real=FLEURS, fake=MMS)
#    -> writes models/probe.joblib
python scripts/rebuild_probe.py       # (see below)

# 3) Run the API + dashboard
nohup python -m uvicorn api.app:app --host 0.0.0.0 --port 8000 &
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

Thresholds: **BLOCK ≥ 0.7, FLAG ≥ 0.5** (calibrated; EER ≈ 0.55).

## Test everything from the command line

```bash
source /home/aditya/venv/bin/activate
cd "/home/aditya/Documents/Default Project/marathi-deepfake-shield"

# health
curl -s localhost:8000/health

# score a real human clip  (expect PASS)
curl -s -F "file=@data/corpus/real_cv/real_fleurs_003.wav" localhost:8000/score

# score a TTS fake clip    (expect FLAG or BLOCK)
curl -s -F "file=@data/corpus/fake_mms/fake_mms_003.wav" localhost:8000/score
curl -s -F "file=@data/corpus/fake_hin2/fake_h2_003.wav" localhost:8000/score

# real-time streaming client (fake clip piped over the websocket)
python -m demo.stream_client --file data/corpus/fake_mms/fake_mms_003.wav
python -m demo.stream_client --file data/corpus/real_cv/real_fleurs_003.wav
```

Expected: real clips → `PASS`; MMS/Hindi fakes → `FLAG`/`BLOCK`.
(Note: `real_0..real_3` sample clips are from `Marathai.mp3`, which the model
scores ~0.75–0.86 — that file appears to be synthetic; use FLEURS clips as the
genuine "real" reference.)

## Rebuilding the probe from the corpus

```bash
source /home/aditya/venv/bin/activate
cd "/home/aditya/Documents/Default Project/marathi-deepfake-shield"

python - <<'EOF'
# embed + fit balanced logistic probe, save to models/probe.joblib
from pathlib import Path
import numpy as np, joblib
from transformers import AutoFeatureExtractor
from sklearn.linear_model import LogisticRegression
from src.audio_utils import load_audio, split_chunks
from src.scorer import FrozenEncoder
from src.baseline import embed_all

enc = FrozenEncoder("facebook/wav2vec2-xls-r-300m")
fe  = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
ROOT = Path(".")

def chunk_up(dirs, label):
    out = []
    for d in dirs:
        for p in (ROOT/d).glob("*.wav"):
            w,_ = load_audio(str(p))
            for c in split_chunks(w):
                if float(np.sqrt((c**2).mean())) < 1e-3: continue
                out.append((c, label))
    return out

data = chunk_up(["data/corpus/real_cv","data/corpus/real_fleurs2/dev-part"], 0) \
     + chunk_up(["data/corpus/fake_mms","data/corpus/fake_mms2","data/corpus/fake_hin"], 1)
X = np.array([c[0] for c in data]); y = np.array([c[1] for c in data])
E = embed_all(enc, fe, list(X), batch_size=8)
clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(E, y)
joblib.dump(clf, "models/probe.joblib")
print("probe saved:", len(X), "chunks")
EOF
```

## Roadmap

1. ✓ Baseline + honest hold-out eval (ACC 0.984, AUC 0.999 unseen) — done
2. ✓ First open Marathi corpus (FLEURS real + MMS-TTS fakes) — done
3. ✓ API + dashboard + live mic + streaming — done
4. Few-shot fine-tune of the head (AASIST-style) on the corpus
5. Second non-MMS fake engine (XTTS-v2 / Indic voice cloning) → open-set eval
6. Scale corpus to 50h+, latency < 500 ms p99, Docker/k8s + monitoring