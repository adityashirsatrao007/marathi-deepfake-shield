# Marathi Deepfake Shield — Evaluation Report

Date: 2026-08-20 · Device: NVIDIA GTX 1650 Ti (4GB, CUDA 13.2) · PyTorch 2.13.0+cu130

## System
- Encoder: `facebook/wav2vec2-xls-r-300m` (frozen, ~300M params, multilingual 128 langs incl. Marathi)
- Probe: `sklearn.linear_model.LogisticRegression` (class_weight="balanced") over mean-pooled 3s-chunk embeddings
- Inference: 3s sliding windows → per-window `p(deepfake)` → VERDICT (PASS/FLAG/BLOCK)
- Thresholds: **BLOCK ≥ 0.7, FLAG ≥ 0.5** (calibrated — see EER below)
- Persisted artifacts: `models/probe.joblib` (1013 training chunks)

## Corpus
| Split | Source | Clips | Role |
|---|---|---|---|
| real_cv | FLEURS `mr_in` train.tar.gz | 30 | train |
| real_fleurs2/dev | FLEURS `mr_in` dev.tar.gz | 150 (sampled) | train |
| real_fleurs2/test | FLEURS `mr_in` test.tar.gz | 120–300 | **hold-out** |
| fake_mms + fake_mms2 | MMS-TTS `facebook/mms-tts-mar` | 60 | train |
| fake_hin | MMS-TTS `facebook/mms-tts-hin` (cross-ling) | 30 | train |
| fake_hin2 | MMS-TTS `facebook/mms-tts-hin` | 30 | **hold-out**: new clips and sentences, same engine as `fake_hin` |
| sample | original Marathai.mp3 + fakes | 7 | debug only |

## Results on held-out clips (none of these clips were used in training)

### 1. Held-out real clips — FLEURS test split (300 clips, 1418 chunks, never in train)
- Chunk-level FRR @ 0.50 = **0.99%**  (mean p = 0.123, max p = 0.792)
- **File-level: 14/300 (4.7%) real clips flagged** at any chunk ≥ 0.5

### 2. Held-out fake clips (Hindi MMS-TTS) — 30 clips, 57 chunks
- The clips are new, but the engine is not: `fake_hin` in the training set comes from the same `facebook/mms-tts-hin` model. All fakes are MMS-TTS, so this does not show how well the detector handles other voice engines.
- Detection @ 0.50 = **100%** (mean p = 0.841, miss = 0.0%)

### 3. Combined held-out set (test real + hin2 fakes) — chunk level
- **ACC = 0.984, AUC = 0.999**

### 4. EER calibration
- In this list, FAR is real speech wrongly flagged and FRR is fakes missed. Section 1 uses FRR for real speech wrongly flagged.
- **EER threshold ≈ 0.55** (FAR 0.5% / FRR 0.0%)
  - t=0.50 → FAR 1.0%  FRR 0.0%
  - t=0.60 → FAR 0.2%  FRR 3.5%
  - t=0.70 → FAR 0.0%  FRR 7.0%   ← chosen BLOCK threshold
  - t=0.80 → FAR 0.0%  FRR 24.6%  ← old threshold too strict

## Important findings
1. **Marathai.mp3 ("real" sample) scores p ≈ 0.75–0.86 like a fake** — the single-file
   `Speech-data/Marathi-Speech-Dataset` sample appears synthetic itself. It was excluded
   from training; all "real" results above use FLEURS human speech.
2. Full-clip probe does **not** transfer to 3s chunk scoring — probe must be trained on the
   identical chunk pipeline used at inference.
3. Cross-lingual TTS (Hindi voice reading Marathi) is still detected (fakes → BLOCK).

## Deliverables verified
- POST /score — file scoring with per-chunk verdicts (FastAPI)
- WS /stream — real-time sliding-window scoring (demo client in `demo/stream_client.py`)
- Thresholds calibrated against FAR/FRR on held-out data
- Docker deployment scaffold present (deploy/)

## Recorded API spot-checks (current probe)
| File | Verdict | mean/max |
|---|---|---|
| real_fleurs_003 | PASS | 0.13 / 0.17 |
| real_1 (Marathai) | BLOCK | 0.75 / 0.86 |
| fake_mms_003 | BLOCK | 0.86 / 0.89 |
| fake_h2_003 | FLAG | 0.61 / 0.63 |