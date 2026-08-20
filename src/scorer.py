"""Spoof scoring engine built on a frozen pretrained speech encoder + optional head.

Design                         :novel
-------------------------------:----
Wav2Vec2/XLSR (frozen)  --->   clip-level embedding
  `pooled` mean-pooled frames
  `attnattn`  simple attention pooling
Then either:
  - direct classifier head (this repo's WeightsAndBiases-free MLP/LSTM probe)
  - or the HuggingFace ASVspoof fine-tuned checkpoint (`DavidCombei/...`)

The point of this baseline: prove the FULL pipeline (audio -> encoder -> score)
works on this machine BEFORE we invest in the Marathi corpus build.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel

from src.audio_utils import TARGET_SR

ENCODER_CKPT = "facebook/wav2vec2-xls-r-300m"


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        w = torch.softmax(self.score(x).squeeze(-1), dim=1)  # (B, T)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class SpoofHead(nn.Module):
    """Lightweight classifier over pooled encoder embeddings."""

    def __init__(self, emb_dim: int = 1024, hidden: int = 256, num_labels: int = 2, pool: str = "mean"):
        super().__init__()
        self.pool = pool
        self.attn = AttentionPool(emb_dim) if pool == "attn" else None
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.attn is not None:
            pooled = self.attn(x)
        else:
            pooled = x.mean(dim=1)
        return self.fc(pooled)


class FrozenEncoder(nn.Module):
    """Frozen pretrained speech encoder + trainable head."""

    def __init__(self, encoder_ckpt: str = ENCODER_CKPT, head: SpoofHead | None = None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_ckpt)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        emb_dim = self.encoder.config.hidden_size
        self.head = head or SpoofHead(emb_dim)

    @torch.no_grad()
    def embed(self, input_values: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_values=input_values)
        return out.last_hidden_state  # (B, T, D)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        feats = self.embed(input_values)
        return self.head(feats)


@torch.no_grad()
def encode_batch(
    model: FrozenEncoder,
    feature_extractor,
    waves: list[np.ndarray],
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    """Encode a batch of waveforms (float32, 16k, arbitrary length) -> embeddings."""
    model.eval()
    model.to(device)
    embs = []
    for i in range(0, len(waves), batch_size):
        batch = waves[i : i + batch_size]
        inputs = feature_extractor(
            batch, sampling_rate=TARGET_SR, return_tensors="pt", padding=True
        ).to(device)
        feats = model.embed(inputs.input_values)
        pooled = feats.mean(dim=1)  # (B, D) for the probe
        embs.append(pooled.cpu().numpy())
    return np.concatenate(embs, axis=0)


def load_scorer(device):
    """Pretrained end-to-end anti-spoof classifier (ASVspoof5-TUC-N checkpoint).

    Returns (callable, feature_extractor). callable(wave) -> dict{label, score}.
    NOTE: class 1 == 'spoof/deepfake' per TUC-N training convention (0=bonafide).
    If your local validation disagrees, flip SPOOF_LABEL below.
    """
    from transformers import (  # imported lazily to keep API import light
        AutoConfig,
        AutoModelForAudioClassification,
    )
    from src.scorer_config import SPOOF_LABEL

    ckpt = "DavidCombei/wav2vec2-base-ASVSpoof5_TUC-N"
    config = AutoConfig.from_pretrained(ckpt)
    config.id2label = {0: "real", 1: "spoof"}
    config.label2id = {"real": 0, "spoof": 1}
    model = AutoModelForAudioClassification.from_pretrained(ckpt, config=config)
    model.to(device)
    model.eval()
    fe = AutoFeatureExtractor.from_pretrained(ckpt)

    def predict(wave: np.ndarray, sample_rate: int = TARGET_SR) -> dict:
        inputs = fe([wave], sampling_rate=sample_rate, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        pred = int(logits.argmax(dim=-1).item())
        return {
            "label": config.id2label[pred],
            "score": float(probs[0, SPOOF_LABEL].item()),  # prob of spoof
        }

    return predict, fe