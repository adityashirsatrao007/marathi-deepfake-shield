"""Rebuild the logistic probe from the corpus and persist models/probe.joblib.

Usage:
    python scripts/rebuild_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from transformers import AutoFeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audio_utils import load_audio, split_chunks
from src.scorer import FrozenEncoder
from src.baseline import embed_all

ROOT = Path(__file__).resolve().parents[1]

REAL_DIRS = ["data/corpus/real_cv"]
FAKE_DIRS = ["data/corpus/fake_mms", "data/corpus/fake_mms2", "data/corpus/fake_hin"]


def chunk_up(dirs: list[str], label: int):
    out = []
    for d in dirs:
        p = ROOT / d
        if not p.exists():
            print(f"[skip] missing dir {d}")
            continue
        for f in sorted(p.glob("*.wav")):
            w, _ = load_audio(str(f))
            for c in split_chunks(w):
                if float(np.sqrt((c**2).mean())) < 1e-3:
                    continue
                out.append((c, label))
    return out


def main() -> None:
    enc = FrozenEncoder("facebook/wav2vec2-xls-r-300m")
    fe = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")

    data = chunk_up(REAL_DIRS, 0) + chunk_up(FAKE_DIRS, 1)
    assert data, "no audio found — build the corpus first (see README)"
    X = [c[0] for c in data]
    y = np.array([c[1] for c in data])
    print(f"[corpus] {len(X)} chunks (real={int((y == 0).sum())} fake={int((y == 1).sum())})")

    E = embed_all(enc, fe, X, batch_size=8)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(E, y)
    out = ROOT / "models" / "probe.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, str(out))
    print(f"[saved] probe -> {out}")


if __name__ == "__main__":
    main()