"""Time one 3 s window through the full encoder and through the layers the probe needs.

    python scripts/benchmark_latency.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audio_utils import CHUNK_SAMPLES  # noqa: E402
from src.detector import Probe  # noqa: E402
from src.encoder import Encoder  # noqa: E402

RUNS = 30


def main() -> None:
    window = [np.random.default_rng(0).standard_normal(CHUNK_SAMPLES).astype(np.float32)]
    for layer in (None, Probe.load().layer):
        encoder = Encoder(layer=layer)
        for _ in range(3):
            encoder.embed(window)
        times = []
        for _ in range(RUNS):
            t = time.perf_counter()
            encoder.embed(window)
            times.append((time.perf_counter() - t) * 1000)
        name = f"first {layer} layers" if layer else f"all {encoder.n_layers} layers"
        print(f"{name}: median {np.median(times):.0f} ms, p95 {np.percentile(times, 95):.0f} ms "
              f"({RUNS} runs, {encoder.device}, {torch.get_num_threads()} threads)")


if __name__ == "__main__":
    main()
