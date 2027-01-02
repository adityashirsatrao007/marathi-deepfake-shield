"""Download real Marathi speech and generate/collect fakes from four voice engines.

    pip install -r requirements-corpus.txt
    python scripts/build_corpus.py            # about 6 GB of downloads

Writes 16 kHz mono WAVs to data/corpus/<split>/<source>/ and data/corpus/manifest.csv.

Split rules, so that the test numbers mean something:
  * Real: FLEURS dev is train, FLEURS test is test. They share no sentences.
  * Fakes: train clips read FLEURS dev sentences, test clips read FLEURS test sentences.
  * IndicSynth (FreeVC): train and test use different source speakers.
  * Kokoro: train and test use different voices.
  * Real speech comes from four sources, because a detector that has only heard one
    kind of recording learns the recording, not the voice:
      FLEURS     read speech, mixed microphones
      Kathbath   crowd-sourced phone recordings; train and test share no speakers
      IndicTTS   studio recordings; Marathi female and ten speakers of five other
                 languages train, Marathi male tests
      Common Voice   browser recordings; test only, never used for training
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio_utils import TARGET_SR, resample  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
CACHE = CORPUS / "_downloads"
HF = "https://huggingface.co"
MAX_TEXT = 90  # characters; keeps generated clips to a few seconds

# Pinned so a rebuild downloads the same bytes.
REVISIONS = {
    "datasets/google/fleurs": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
    "datasets/vdivyasharma/IndicSynth": "c0a10386b723717aff682f757bd67f72983f269f",
    "datasets/SPRINGLab/IndicTTS_Marathi": "53ee367088c223405d8e5e485cf30cc1f47249ba",
    "datasets/Srijan-Upadhyay/marathi-tts-kathbath": "3ac0ddee11d9ee8669184d685b691996ddc25d8b",
    "datasets/ybelkada/common_voice_mr_11_0_copy": "26264dde89b4e1a031e813a9a62caa0bf81efb5b",
    "facebook/mms-tts-mar": "7af4a6db1df2eb20042d24cc7c180a492df1cc13",
    "facebook/mms-tts-hin": "1d83b223ec78e30b944f7d96bd117eb3d7023303",
    "codebucketsolutions/bolo-syspin-marathi-female": "78c765d9d729b20a1297e53ed8f9f658062f0925",
    "codebucketsolutions/bolo-syspin-marathi-male": "daee212b8f9d7bdf9bf8c39f348dacad36e2faaa",
    "shreyask/bol-tts-marathi": "b0f735dc308f0e65820fb02edf52855cda2794e7",
}


# One female and one male studio speaker per language: (revision, number of files).
STUDIO_OTHER = {
    "Assamese": ("2187894443283507696220237bb4f3c21639a69f", 4),
    "Kannada": ("2ec438c4d144855ed6195d4aaefbda94bf896d2f", 6),
    "Punjabi": ("21c3b1f0340a6fbdb5483e9dd1781ec45cc0cd90", 3),
    "Rajasthani": ("ba808bd87a851806d99e54ee99f93318f8d80806", 4),
    "Telugu": ("7ab3c18491bef3f5d4e820c2701b5f78f54031d6", 4),
}


def fetch(repo: str, path: str) -> Path:
    dest = CACHE / repo.replace("/", "__") / path
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF}/{repo}/resolve/{REVISIONS[repo]}/{path}"
    print(f"[download] {url}", flush=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.rename(dest)
    return dest


def fleurs(split: str) -> list[tuple[str, str, bytes]]:
    """(wav name, sentence, wav bytes), one recording per row, in a fixed shuffled order."""
    repo = "datasets/google/fleurs"
    rows = [r.rstrip("\n").split("\t") for r in open(fetch(repo, f"data/mr_in/{split}.tsv"), encoding="utf-8")]
    text = {r[1]: r[2] for r in rows}
    with tarfile.open(fetch(repo, f"data/mr_in/audio/{split}.tar.gz")) as tar:
        audio = {Path(m.name).name: tar.extractfile(m).read() for m in tar if m.name.endswith(".wav")}
    names = sorted(n for n in audio if n in text)
    random.Random(0).shuffle(names)
    return [(n, text[n], audio[n]) for n in names]


def sentences(clips, n: int, skip: int = 0) -> list[str]:
    seen = dict.fromkeys(t for _, t, _ in clips if 30 <= len(t) <= MAX_TEXT and t.isprintable())
    clean = [t for t in seen if not any(c.isascii() and c.isalnum() for c in t)]
    return [clean[(skip + i) % len(clean)] for i in range(n)]


def save(split: str, source: str, i: int, wave: np.ndarray, sr: int, rows: list, label: int, detail: str = ""):
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    wave = resample(wave, sr, TARGET_SR)
    peak = float(np.abs(wave).max())
    if peak > 1:
        wave = wave / peak
    path = CORPUS / split / source / f"{source}_{i:03d}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, TARGET_SR)
    rows.append([path.relative_to(ROOT).as_posix(), split, source, label, detail])


# --- engines: each returns synth(text, i) -> (wave, sample_rate) ---

def mms(repo: str):
    import torch
    from transformers import AutoTokenizer, VitsModel

    for f in ("config.json", "vocab.json", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"):
        folder = fetch(repo, f).parent
    model, tok = VitsModel.from_pretrained(folder).eval(), AutoTokenizer.from_pretrained(folder)

    def synth(text, i):
        torch.manual_seed(i)
        with torch.inference_mode():
            return model(**tok(text, return_tensors="pt")).waveform[0].numpy(), model.config.sampling_rate
    return synth


def syspin(gender: str):
    import onnxruntime as ort

    repo = f"codebucketsolutions/bolo-syspin-marathi-{gender}"
    ids = {}
    for line in open(fetch(repo, "tokens.txt"), encoding="utf-8"):
        char, _, idx = line.rstrip("\n").rpartition(" ")
        ids[char or " "] = int(idx)
    session = ort.InferenceSession(str(fetch(repo, "model.onnx")), providers=["CPUExecutionProvider"])
    blank = int(session.get_modelmeta().custom_metadata_map["blank_id"])

    def synth(text, i):
        tokens = [blank]
        for c in text:
            if c in ids:
                tokens += [ids[c], blank]
        out = session.run(None, {
            "input": np.array([tokens], dtype=np.int64),
            "input_lengths": np.array([len(tokens)], dtype=np.int64),
            "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
        })
        return out[0].squeeze(), 22050
    return synth


def kokoro(voices: list[str]):
    import kokoro.pipeline as kp
    import torch
    from kokoro import KModel, KPipeline

    repo = "shreyask/bol-tts-marathi"
    kp.LANG_CODES["m"] = "mr"
    model = KModel(repo_id=repo, config=str(fetch(repo, "config.json")),
                   model=str(fetch(repo, "kokoro-mr-v1_0.pth"))).eval()
    pipe = KPipeline(lang_code="m", repo_id=repo, model=model)
    packs = [torch.load(fetch(repo, f"voices/{v}.pt"), weights_only=True) for v in voices]

    def synth(text, i):
        k = i % len(voices)
        parts = [r.audio.numpy() for r in pipe(text, voice=packs[k])]
        return np.concatenate(parts), 24000
    return synth


def parquet_audio(path: Path, n: int, by: str, keep=lambda value: True, audio: str = "audio",
                  take_turns: bool = True):
    """Yield (wave, sr, row["by"]) for n rows where keep(row["by"]).

    Rows are spread evenly over the file, or with `take_turns` they rotate between the
    values of `by`, so that every speaker is heard.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    values = pf.read(columns=[by])[by].to_pylist()
    turn: dict = {}
    order = []
    for row, v in enumerate(values):
        if keep(v):
            turn[v] = turn.get(v, 0) + 1
            order.append((turn[v], row))
    if take_turns:
        rows = [row for _, row in sorted(order)[:n]]
    else:
        rows = [order[int(k)][1] for k in np.linspace(0, len(order) - 1, n)]
    start = 0
    for g in range(pf.num_row_groups):
        size = pf.metadata.row_group(g).num_rows
        local = [row - start for row in sorted(rows) if start <= row < start + size]
        if local:
            for item in pf.read_row_group(g, columns=[audio]).take(local)[audio].to_pylist():
                yield *sf.read(io.BytesIO(item["bytes"]), dtype="float32"), values[start + local.pop(0)]
        start += size


def studio_other(language: str, last: bool, n: int):
    """n clips from the first or last 100 rows of an IndicTTS language, without fetching the other gigabytes."""
    import fsspec
    import pyarrow.parquet as pq

    cached = CACHE / "studio_other" / f"{language}_{'last' if last else 'first'}_{n}.parquet"
    if not cached.exists():
        revision, files = STUDIO_OTHER[language]
        shard = f"data/train-{files - 1 if last else 0:05d}-of-{files:05d}.parquet"
        url = f"{HF}/datasets/SPRINGLab/IndicTTS_{language}/resolve/{revision}/{shard}"
        for attempt in range(5):
            print(f"[download] part of {url}", flush=True)
            try:
                with fsspec.open(url, block_size=1 << 22, client_kwargs={"trust_env": True}) as f:
                    pf = pq.ParquetFile(f)
                    table = pf.read_row_group(pf.num_row_groups - 1 if last else 0, columns=["audio", "gender"])
                break
            except OSError:  # Hugging Face rate-limits anonymous downloads for a few minutes
                if attempt == 4:
                    raise
                time.sleep(90)
        cached.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.take(np.linspace(0, len(table) - 1, n).astype(int)), cached)
    for item in pq.read_table(cached).to_pylist():
        yield *sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32"), f"{language}-{item['gender']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-fakes", type=int, default=60, help="clips per engine")
    ap.add_argument("--test-fakes", type=int, default=50, help="clips per engine")
    args = ap.parse_args()
    rows: list = []

    clips = {"train": fleurs("dev"), "test": fleurs("test")}
    for split, n in (("train", 150), ("test", 300)):
        for i, (name, _, raw) in enumerate(clips[split][:n]):
            wave, sr = sf.read(io.BytesIO(raw), dtype="float32")
            save(split, "real_fleurs", i, wave, sr, rows, 0, name)

    def add(split, source, label, clips, name):
        start = sum(r[1:3] == [split, source] for r in rows)
        for i, (wave, sr, value) in enumerate(clips, start):
            save(split, source, i, wave, sr, rows, label, f"{name}={value}")

    for split, shard, gender in (("train", 0, 0), ("test", 3, 1)):
        path = fetch("datasets/SPRINGLab/IndicTTS_Marathi", f"data/train-{shard:05d}-of-00004.parquet")
        add(split, "real_indictts", 0,
            parquet_audio(path, 60, "gender", lambda g, want=gender: g == want, take_turns=False), "gender")

    for language in STUDIO_OTHER:
        for last in (False, True):
            add("train", "real_studio_other", 0, studio_other(language, last, 12), "speaker")

    for shard in (0, 37):  # one female and one male shard
        path = fetch("datasets/Srijan-Upadhyay/marathi-tts-kathbath", f"marathi/train-{shard:05d}-of-00038.parquet")
        for split, mine in (("train", lambda s: int(s) % 2 == 0), ("test", lambda s: int(s) % 2 == 1)):
            add(split, "real_kathbath", 0,
                parquet_audio(path, 40, "speaker_id", mine, "audio_filepath"), "speaker")

    path = fetch("datasets/ybelkada/common_voice_mr_11_0_copy", "data/test-00000-of-00001-1e0388a6f690ab2e.parquet")
    add("test", "real_commonvoice", 0, parquet_audio(path, 100, "client_id"), "client")

    counts = {"train": args.train_fakes, "test": args.test_fakes}
    for source, make in {
        "fake_mms_mar": lambda s: mms("facebook/mms-tts-mar"),
        "fake_mms_hin": lambda s: mms("facebook/mms-tts-hin"),
        "fake_syspin_f": lambda s: syspin("female"),
        "fake_syspin_m": lambda s: syspin("male"),
        "fake_kokoro": lambda s: kokoro({"train": ["mf_asha", "mm_vivek"], "test": ["mf_mukta", "mm_dnyanesh"]}[s]),
    }.items():
        for split, n in counts.items():
            n = n // 2 if source.startswith("fake_syspin") else n  # two voices of one engine
            synth = make(split)
            for i, text in enumerate(sentences(clips[split], n, skip=7 * len(source))):
                save(split, source, i, *synth(text, i), rows, 1)
            print(f"[{split}] {source}: {n} clips", flush=True)

    for split, shards in (("train", (0, 72)), ("test", (36, 108, 143))):
        for shard in shards:
            path = fetch("datasets/vdivyasharma/IndicSynth", f"Marathi/train-{shard:05d}-of-00144.parquet")
            n = -(-counts[split] // len(shards))
            add(split, "fake_freevc", 1,
                parquet_audio(path, n, "Source Speaker_ID", take_turns=False), "source_speaker")

    with open(CORPUS / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "source", "label", "detail"])
        w.writerows(rows)
    print(f"[done] {len(rows)} clips -> {CORPUS / 'manifest.csv'}")


if __name__ == "__main__":
    main()
