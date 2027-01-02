# Marathi Deepfake Shield

[![CI](https://github.com/adityashirsatrao007/marathi-deepfake-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/adityashirsatrao007/marathi-deepfake-shield/actions/workflows/ci.yml)

Detects AI-generated and voice-cloned Marathi speech in uploaded files and live audio.
A frozen 300M-parameter speech encoder (wav2vec2 XLS-R) feeds a small trained classifier, served
with FastAPI, a WebSocket stream and a web dashboard. It runs on a CPU.

![Dashboard scoring a fake clip and a live microphone](docs/dashboard.png)

## Results

The first version scored AUC 0.999, on one source of real speech and one family of fake voices.
Tested on other sources, it turned out to have learned the recording and not the voice: it
flagged **every** studio recording of a real person and missed **every** fake from one engine.
The current version is trained on more varied speech and tested against that failure.

![Fakes caught and real speech wrongly flagged, by source](docs/results.png)

| Test split, clean audio | Original model | Current model |
|---|---|---|
| Fakes caught, four voice engines | 201 of 251 | **251 of 251** |
| Real speech wrongly flagged, Common Voice (never trained on) | 60 of 100 | **3 of 100** |
| Real speech wrongly flagged, all four sources | 152 of 540 | **28 of 540** |

**Where it still fails**

- **New voice engines.** When an engine is left out of training, between 20% and 98% of its fakes are
  caught (green bars). They still rank above real speech (AUC 0.95 or more), so the fix is new training
  data and a new threshold, not a new model.
- **Background noise.** At 15 dB, up to 34% of real clips are flagged. Phone-quality audio is fine.
- **Studio recordings.** 17% of real studio clips are flagged.

[REPORT.md](REPORT.md) has the data, method, confidence intervals and limits.
This is a research project, not something to block real calls with.

## Run it

Needs Python 3.12. The first start downloads the encoder (1.2 GB). The trained classifier is in the repo.

```bash
git clone https://github.com/adityashirsatrao007/marathi-deepfake-shield.git
cd marathi-deepfake-shield
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"
pip install -r requirements.txt
uvicorn api.app:app --port 8000
```

Open http://localhost:8000, then pick a sample clip, upload a file or start the microphone.

With Docker: `docker compose -f deploy/docker-compose.yml up --build`

From the command line:

```bash
curl -s -F "file=@data/eval/sample/fake/kokoro.wav" localhost:8000/score
python -m demo.stream_client --file data/eval/sample/fake/mms_marathi.wav
```

## How it works

```
audio ─> 16 kHz mono ─> 3 s windows ─> XLS-R, first 18 of 24 layers ─> mean pool ─> logistic probe ─> p(fake)
```

- **A frozen encoder and a linear probe** suit about 700 training clips: 1,025 weights to learn instead of 300 million.
- **Layer 18 instead of the last.** It was the best layer in cross-validation on unseen sources, and skipping the last
  six layers cuts a window from 837 to 674 ms (median of 30 runs, 4 CPU cores).
- **Verdicts.** A file is `BLOCK` if any window scores 0.92 or more, `FLAG` if the mean is 0.63 or more, otherwise `PASS`.
- **Live audio** is scored once a second on the latest 3 s. If inference is slower than that, windows are
  skipped, so the verdict never falls behind the call.

## API

| Endpoint | Description |
|---|---|
| `POST /score` | multipart `file` (wav, mp3, flac, ogg; 50 MB and 15 minutes at most): per-window scores and a verdict |
| `WS /stream?sample_rate=48000` | binary frames of mono 16-bit PCM: `BUFFERING`, `SILENCE`, or a verdict with its score |
| `GET /health` | device, encoder, layer and thresholds |
| `GET /files`, `GET /audio/...` | the sample clips shown in the dashboard |

Set `MDS_TOKEN` to require `Authorization: Bearer <token>` on `/score` and `/stream`. Browsers cannot send
that header on a WebSocket, so `/stream` also accepts `?token=`. Open the dashboard as `/#token=<token>`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -m "not model"   # seconds, no download: API, audio handling, auth, streaming
pytest -m model         # real encoder and shipped probe on the sample clips
```

CI runs both, plus lint, a dependency audit and a Docker smoke test.

## Reproduce the results

About 8 GB of downloads and two hours on 4 CPU cores.

```bash
pip install -r requirements-corpus.txt
python scripts/build_corpus.py          # download real speech, generate and collect fakes
python scripts/embed_corpus.py          # run the encoder, resumable
python scripts/train_and_evaluate.py    # models/probe.npz and results/metrics.json
python scripts/plot_results.py          # docs/results.png
```

## Layout

```
api/       FastAPI service and dashboard
src/       audio handling, encoder, detector
scripts/   corpus, training, evaluation, latency
models/    the trained probe (5 KB)
results/   metrics behind every number above
data/eval/sample/   ten clips from the test split, with their sources
```

## Next

1. Add engines, starting with commercial voice cloning, and re-check on a source nobody has looked at yet.
2. Train with more kinds of noise.
3. Fine-tune the top encoder layers on a GPU and compare with the probe.

## Licence

The code is MIT. Some training fakes come from MMS-TTS and IndicSynth, which are CC BY-NC 4.0, so check
those terms before any commercial use of the probe. Sample clip sources are in
[data/eval/sample/README.md](data/eval/sample/README.md).
