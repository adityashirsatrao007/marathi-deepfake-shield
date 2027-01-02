"""Frozen wav2vec2 XLS-R encoder that turns 3 s windows into fixed-size embeddings."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel

ENCODER_CKPT = "facebook/wav2vec2-xls-r-300m"
# Pinned: the shipped probe is only valid for these exact weights.
ENCODER_REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Encoder:
    """Mean-pooled hidden states of XLS-R.

    With `layer=k`, transformer blocks after k are dropped, so a probe on an
    intermediate layer also costs less to run.
    """

    def __init__(self, layer: int | None = None, device: torch.device | None = None):
        self.device = device or default_device()
        self.model = AutoModel.from_pretrained(ENCODER_CKPT, revision=ENCODER_REVISION).eval().to(self.device)
        self.n_layers = self.model.config.num_hidden_layers
        self.layer = layer
        if layer is not None and layer < self.n_layers:
            # hidden_states[k] is taken before the encoder's final layer norm.
            self.model.encoder.layers = self.model.encoder.layers[:layer]
            self.model.encoder.layer_norm = torch.nn.Identity()

    def _inputs(self, chunks: list[np.ndarray]) -> torch.Tensor:
        x = np.stack(chunks).astype(np.float32)
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-7)
        return torch.from_numpy(x).to(self.device)

    @torch.inference_mode()
    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        """Equal-length chunks -> (n_chunks, dim)."""
        return self.model(self._inputs(chunks)).last_hidden_state.mean(dim=1).cpu().numpy()

    @torch.inference_mode()
    def embed_all_layers(self, chunks: list[np.ndarray]) -> np.ndarray:
        """Equal-length chunks -> (n_chunks, n_layers + 1, dim). Index 0 is the block-0 input."""
        states = self.model(self._inputs(chunks), output_hidden_states=True).hidden_states
        return torch.stack([s.mean(dim=1) for s in states], dim=1).cpu().numpy()
