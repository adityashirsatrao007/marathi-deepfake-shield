# Evaluation report

Every number here comes from `results/metrics.json`, written by `scripts/train_and_evaluate.py`.
Date: 2027-01-02. CPU only.

## Question

The first version of this project reported AUC 0.999. Its fakes all came from one family of
voices (MMS-TTS) and its real speech all came from one corpus (FLEURS). So the score could mean
"detects synthetic speech" or only "tells FLEURS recordings from MMS-TTS output". This report
separates the two.

## Data

1,501 clips. Real speech has four sources, fakes have four engines.

| Real source | Recording | Train clips | Test clips | Kept apart by |
|---|---|---|---|---|
| FLEURS `mr_in` | read speech, mixed microphones | 150 (dev split) | 300 (test split) | sentence |
| Kathbath | crowd-sourced phone recordings | 80 | 80 | speaker |
| IndicTTS | studio | 60 Marathi female, 120 from ten speakers of five other languages | 60 Marathi male | speaker |
| Common Voice 11 | volunteers' own devices | none | 100 | whole source |

| Fake engine | Type | Train clips | Test clips | New in the test clips |
|---|---|---|---|---|
| MMS-TTS (Marathi, Hindi) | VITS | 120 | 100 | sentences |
| SYSPIN (female, male) | VITS | 60 | 50 | sentences |
| Kokoro, Marathi fine-tune | StyleTTS 2 | 60 | 50 | sentences and voices |
| FreeVC, from IndicSynth | voice conversion | 60 | 51 | source speakers |

Each train clip is also used once more, either as a phone call (8 kHz, 8-bit mu-law) or with pink
noise at 10 to 25 dB. Test clips are scored clean, and a subset as a phone call and with noise at 15 dB.

## Method

- Frozen `facebook/wav2vec2-xls-r-300m`, mean-pooled over 3 s windows, then logistic regression.
  Every source counts equally in training.
- **Layer and regularisation** (layer 18 of 24, C = 0.001) have the lowest mean EER over 12 folds. Each
  fold is scored by a probe that saw neither that real source nor that fake engine.
- **Thresholds** (FLAG 0.63, BLOCK 0.92) come from 5-fold cross-validation on the train split,
  grouped by speaker where the corpus names one.
- A clip counts as flagged when the API would answer FLAG or BLOCK: mean score at least FLAG, or
  any window at least BLOCK.

## Results on the test split, clean audio

Brackets are 95% Wilson intervals.

| Real speech wrongly flagged | Original model | Current model | Same recipe without this source |
|---|---|---|---|
| FLEURS | 1/300 (0%) | 14/300 (5%) [3-8] | 16/300 (5%) |
| Kathbath | 31/80 (39%) | 1/80 (1%) [0-7] | 2/80 (2%) |
| IndicTTS studio | 60/60 (100%) | 10/60 (17%) [9-28] | 60/60 (100%) |
| Common Voice | 60/100 (60%) | 3/100 (3%) [1-8] | never trained on |

| Fakes caught | Original model | Current model | Same recipe without this engine |
|---|---|---|---|
| MMS-TTS | 100/100 | 100/100 [96-100] | 20/100 (20%), AUC 0.950 |
| SYSPIN | 50/50 | 50/50 [93-100] | 18/50 (36%), AUC 0.966 |
| Kokoro | 0/50 | 50/50 [93-100] | 49/50 (98%), AUC 0.991 |
| FreeVC | 51/51 | 51/51 [93-100] | 22/51 (43%), AUC 0.958 |

AUC compares an engine's clips with all 540 real test clips. For the current model it is 0.998 or
higher for every engine. For the original model it is 0.956, 0.930, 0.288 and 0.876, in table order.

The original model is a rebuild of the first version's recipe: last layer, FLEURS against MMS-TTS,
clean audio, thresholds 0.5 and 0.7. Its weights were never published, so the exact clips differ.

## Results with degraded audio, current model

| | Clean | Phone call | Noise, 15 dB |
|---|---|---|---|
| FLEURS flagged | 14/300 (5%) | 3/100 (3%) | 16/100 (16%) |
| Kathbath flagged | 1/80 (1%) | 1/40 (2%) | 5/40 (12%) |
| IndicTTS studio flagged | 10/60 (17%) | 6/30 (20%) | 4/30 (13%) |
| Common Voice flagged | 3/100 (3%) | 1/50 (2%) | 17/50 (34%) |
| All fakes caught | 251/251 | 148/150 | 145/150 |

## What this shows

1. **The original model had learned the recording, not the voice.** It flagged all 60 studio
   recordings of a real person and passed all 50 Kokoro fakes, while scoring almost perfectly on
   the corpus it was developed on.
2. **Variety in the real speech mattered as much as variety in the fakes.** With one studio speaker
   in training (an intermediate run, not in the metrics file), real studio speech was still mostly
   flagged. Ten more speakers, in other languages,
   brought that down to 17%.
3. **An unseen engine is ranked well but often not caught.** AUC stays at 0.95 or above, yet at the
   shipped threshold the catch rate falls to between 20% and 98%. Scores for a new engine shift
   towards real, so the threshold has to be set again when an engine is added.
4. **Telephone audio is fine, noise is not.** Noise mostly causes false alarms.

## Limits

- The test split was looked at during development. Kathbath and more studio speakers were added
  after seeing studio speech fail, and the threshold rule was revised after seeing false alarms.
  The thresholds themselves are computed from train clips only, but these numbers may be somewhat
  optimistic. A fresh source would be the fairest next check.
- For MMS-TTS and SYSPIN, test clips use the same voices as training with new sentences.
- Kokoro and the studio test speech are related: the Kokoro voices used for testing were trained on
  IndicTTS recordings.
- No commercial engine (such as ElevenLabs), replayed audio or deliberate evasion was tested.
- FLEURS does not name speakers, so a speaker could appear in both its dev and test splits.
- A rebuilt corpus will differ slightly: downloads are pinned, but SYSPIN and Kokoro generation is not seeded.
- Samples are small. Read the intervals, not only the percentages.

## Earlier results

The report dated 2026-08-20 gave window-level accuracy 0.984 and AUC 0.999 on FLEURS and Hindi MMS-TTS,
with 14 of 300 real clips flagged at any window of 0.5 or more. Those figures used a probe that was
not published, so they have not been reproduced here. They describe one real source and one engine.
