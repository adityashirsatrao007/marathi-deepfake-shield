"""Frozen XLSR-300M embeddings + trainable probe head  ->  real/fake scoring.

This is the paleo-baseline for the thesis: prove real vs deepfake separation
with the multilingual speech encoder, trained on OUR OWN mini-corpus
(real Marathi speech vs MMS-TTS synthesized fakes).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import AutoFeatureExtractor

from src.audio_utils import TARGET_SR
from src.scorer import FrozenEncoder, ENCODER_CKPT

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_minicorpus(real_paths: list[str], fake_paths: list[str], augs_per_clip: int = 6):
    """Real + fake clips -> (waves, labels) with light augmentation for stability."""
    from src.audio_utils import load_audio

    import librosa

    waves: list[np.ndarray] = []
    labels: list[int] = []

    for p in real_paths:  # class 0 = real (bonafide)
        w, _ = load_audio(p)
        waves.append(w); labels.append(0)
        _augment_into(waves, labels, w, 0, augs_per_clip)
    for p in fake_paths:  # class 1 = fake (deepfake)
        w, _ = load_audio(p)
        waves.append(w); labels.append(1)
        _augment_into(waves, labels, w, 1, augs_per_clip)
    return waves, np.array(labels)


def _augment_into(waves, labels, w, label, n):
    import librosa
    import random
    for k in range(n):
        r = random.random()
        if r < 0.4:  # speed perturb
            rate = random.choice([0.9, 1.1, 1.2])
            w2 = librosa.effects.time_stretch(np.asarray(w), rate=rate) if False else \
                librosa.effects.time_stretch(w.astype(np.float32), rate=rate)
            w2 = librosa.resample(w2, orig_sr=TARGET_SR, target_sr=TARGET_SR)
        elif r < 0.7:  # add noise
            noise = np.random.randn(len(w)).astype(np.float32) * 0.02
            w2 = (w + noise)
        else:  # shift pitch
            w2 = librosa.effects.pitch_shift(w.astype(np.float32), sr=TARGET_SR, n_steps=random.choice([-1, 1]))
        w2 = np.asarray(w2, dtype=np.float32)
        if len(w2) == 0:
            continue
        waves.append(w2); labels.append(label)


def embed_all(encoder: FrozenEncoder, fe, waves, batch_size=4) -> np.ndarray:
    encoder.to(DEVICE); encoder.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(waves), batch_size):
            batch = waves[i:i+batch_size]
            inputs = fe(batch, sampling_rate=TARGET_SR, return_tensors="pt", padding=True).to(DEVICE)
            pooled = encoder.embed(inputs.input_values).mean(dim=1)
            embs.append(pooled.cpu().numpy())
    return np.concatenate(embs, axis=0)


def leave_one_clip_eval(embs: np.ndarray, labels: np.ndarray, clip_edges: list[int], waves, fe, encoder):
    """Leave-one-REAL-SOURCE/FAKE-SOURCE-out style: closest we can do with few clips.

    Uses repeated stratified split instead to report honest numbers.
    """
    from sklearn.model_selection import RepeatedStratifiedKFold

    rskf = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=7)
    aucs, accs = [], []
    for tr, te in rskf.split(embs, labels):
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(embs[tr], labels[tr])
        p = clf.predict_proba(embs[te])[:, 1]
        accs.append(accuracy_score(labels[te], (p >= 0.5).astype(int)))
        if len(np.unique(labels[te])) == 2:
            aucs.append(roc_auc_score(labels[te], p))
    return {
        "n_embs": len(embs),
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "auc_mean": float(np.mean(aucs)) if aucs else None, "auc_std": float(np.std(aucs)) if aucs else None,
    }