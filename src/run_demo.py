"""End-to-end baseline demo (v2 - corrected model choice).

OLD (broken): DavidCombei ASVSpoof5 checkpoint -> constant 0.905 output on every input.
NEW (correct): frozen XLSR-300M embeddings + trained probe head on our own
              real-MARATHI vs TTS-deepfake corpus. This is also month-2/3 thesis work.

Run:
    python -m src.run_demo --out data/eval/sample
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.audio_utils import load_audio, TARGET_SR
from src.baseline import build_minicorpus, embed_all, leave_one_clip_eval
from src.scorer import FrozenEncoder, ENCODER_CKPT
from transformers import AutoFeatureExtractor, AutoModel

REAL_DATASET_ID = "Speech-data/Marathi-Speech-Dataset"
REAL_FILENAME = "Marathai.mp3"
TTS_MODEL = "facebook/mms-tts-mar"

DEMO_SENTENCES = [
    "नमस्कार, मला सरकारी योजनेबद्दल माहिती हवी आहे.",
    "माझ्या खात्यातून पैसे वजा झाले, मला मदत हवी आहे.",
    "बँकेतून कोणी फोन केला का ते तपासा.",
]


def fetch_real(out_dir: Path) -> list[str]:
    from huggingface_hub import hf_hub_download
    import soundfile as sf

    real_dir = out_dir / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    mp3 = hf_hub_download(repo_id=REAL_DATASET_ID, filename=REAL_FILENAME, repo_type="dataset")
    wave, _ = load_audio(mp3)
    duration = len(wave) / TARGET_SR
    n = max(1, min(5, int(duration // 10)))
    paths = []
    for i in range(n):
        seg = wave[i * 10 * TARGET_SR : (i + 1) * 10 * TARGET_SR]
        if len(seg) == 0:
            continue
        dest = real_dir / f"real_{i}.wav"
        sf.write(str(dest), seg, TARGET_SR)
        paths.append(str(dest))
    return paths


def synth_fakes(out_dir: Path, sentences: list[str]) -> list[str]:
    from transformers import VitsModel, AutoTokenizer
    import soundfile as sf

    fake_dir = out_dir / "fake"
    fake_dir.mkdir(parents=True, exist_ok=True)
    model = VitsModel.from_pretrained(TTS_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL)
    model.eval()
    paths = []
    for i, s in enumerate(sentences):
        inputs = tokenizer(s, return_tensors="pt")
        with torch.no_grad():
            wav = model(**inputs).waveform.squeeze().numpy()
        dest = fake_dir / f"fake_{i}.wav"
        sf.write(str(dest), wav, TARGET_SR)
        paths.append(str(dest))
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval/sample")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device}")

    if args.no_download:
        real = sorted(str(p) for p in (out_dir / "real").glob("*.wav"))
        fake = sorted(str(p) for p in (out_dir / "fake").glob("*.wav"))
    else:
        real = fetch_real(out_dir)
        fake = synth_fakes(out_dir, DEMO_SENTENCES)
    assert real and fake, f"No audio in {out_dir}"
    print(f"[data] {len(real)} real clips, {len(fake)} deepfake clips")

    waves, labels = build_minicorpus(real, fake, augs_per_clip=6)
    print(f"[corpus] {len(waves)} samples after augmentation "
          f"(real={int((labels==0).sum())}, fake={int((labels==1).sum())})")

    print(f"\n[1] Loading frozen encoder {ENCODER_CKPT} ...")
    fe = AutoFeatureExtractor.from_pretrained(ENCODER_CKPT)
    # load encoder lightweight: reuse FrozenEncoder but avoid re-download via cache
    encoder = FrozenEncoder(ENCODER_CKPT)

    print("[2] Embedding all clips ...")
    embs = embed_all(encoder, fe, waves)

    print("[3] Leave-split-out probe eval (logistic regression, repeated 4-fold)")
    res = leave_one_clip_eval(embs, labels, [len(real)], waves, fe, encoder)
    for k, v in res.items():
        if isinstance(v, float):
            print(f"   {k} = {v:.4f}")
        else:
            print(f"   {k} = {v}")

    print("\n[verdict] NOTE: on a toy 4-real/3-fake corpus the numbers are indicative "
          "only; the real thesis result needs the full Marathi corpus (50+ h).")

    # show a small per-file feel
    clf = None
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000).fit(embs, labels)
    for p in real + fake:
        w, _ = load_audio(p)
        from src.baseline import embed_all as _e
        e = _e(encoder, fe, [w])[0]
        prob = clf.predict_proba([e])[0][1]
        truth = "real" if p.split("/")[-1].startswith("real") else "fake"
        print(f"  {Path(p).name:12s} truth={truth:5s} p(deepfake)={prob:.3f}")


if __name__ == "__main__":
    main()