"""Embed the corpus with every XLS-R layer and cache the result.

    python scripts/embed_corpus.py            # resumable; about an hour on 4 CPU cores

Each train clip is embedded clean and once more as either a phone call or with
background noise. A fixed subset of test clips is embedded under both conditions.
Output: data/corpus/embeddings/*.npz, one file per split, source and condition.
"""
from __future__ import annotations

import csv
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio_utils import load_audio, speech_chunks  # noqa: E402
from src.augment import phone_call, pink_noise  # noqa: E402
from src.encoder import Encoder  # noqa: E402

OUT = ROOT / "data" / "corpus" / "embeddings"
# Test clips per degraded condition.
TEST_SUBSET = {"real_fleurs": 100, "real_indictts": 30, "real_kathbath": 40, "real_commonvoice": 50}
TEST_SUBSET_FAKE = 25


def jobs():
    groups: dict = {}
    with open(ROOT / "data" / "corpus" / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            groups.setdefault((r["split"], r["source"]), []).append(r["path"])
    for (split, source), paths in groups.items():
        yield split, source, "clean", paths
    for (split, source), paths in groups.items():
        if split == "train":
            yield split, source, "phone", paths[::2]
            yield split, source, "noise", paths[1::2]
        else:
            n = TEST_SUBSET.get(source, TEST_SUBSET_FAKE)
            step = max(1, len(paths) // n)
            yield split, source, "phone", paths[::step][:n]
            yield split, source, "noise", paths[::step][:n]


def degrade(wave: np.ndarray, condition: str, split: str, path: str) -> np.ndarray:
    if condition == "phone":
        return phone_call(wave)
    if condition == "noise":
        rng = np.random.default_rng(zlib.crc32(path.encode()))
        return pink_noise(wave, 15.0 if split == "test" else rng.uniform(10, 25), rng)
    return wave


def embed_group(encoder: Encoder, split: str, source: str, condition: str, paths: list[str], dest: Path) -> None:
    chunks, clip, seconds = [], [], []
    for i, p in enumerate(paths):
        for _, c, sec in speech_chunks(degrade(load_audio(ROOT / p), condition, split, p)):
            chunks.append(c)
            clip.append(i)
            seconds.append(sec)
    t = time.time()
    emb = np.concatenate([encoder.embed_all_layers(chunks[i:i + 8]) for i in range(0, len(chunks), 8)])
    np.savez(dest, emb=emb.astype(np.float32), clip=np.array(clip), seconds=np.array(seconds), paths=np.array(paths))
    print(f"[{split}] {source} {condition}: {len(paths)} clips, {len(chunks)} windows, {time.time() - t:.0f}s",
          flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    encoder = None
    for split, source, condition, paths in jobs():
        dest = OUT / f"{split}__{source}__{condition}.npz"
        if not dest.exists():
            encoder = encoder or Encoder()
            embed_group(encoder, split, source, condition, paths, dest)


if __name__ == "__main__":
    main()
