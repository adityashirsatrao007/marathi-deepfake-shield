"""Train the probe and write the evaluation, from cached embeddings.

    python scripts/train_and_evaluate.py      # models/probe.npz, results/metrics.json

Nothing here is tuned on test clips. The layer, the regularisation and the thresholds
come from cross-validation on the train split. For the layer and regularisation, each
fold is scored by a probe that has seen neither that source of real speech nor that
fake voice engine.
"""
from __future__ import annotations

import csv
import json
import sys
import warnings
import zlib
from functools import cache
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detector import Probe  # noqa: E402

warnings.filterwarnings("ignore", "'C' was deprecated", FutureWarning)  # scikit-learn 1.10+

EMB = ROOT / "data" / "corpus" / "embeddings"
ENGINES = {
    "MMS-TTS": ["fake_mms_mar", "fake_mms_hin"],
    "SYSPIN VITS": ["fake_syspin_f", "fake_syspin_m"],
    "Kokoro": ["fake_kokoro"],
    "FreeVC": ["fake_freevc"],
}
REAL = {
    "FLEURS": ["real_fleurs"],
    "Kathbath": ["real_kathbath"],
    "IndicTTS studio": ["real_indictts"],
    "Common Voice": ["real_commonvoice"],  # test only
}
TRAIN_REAL = {
    "FLEURS": ["real_fleurs"],
    "Kathbath": ["real_kathbath"],
    "IndicTTS studio": ["real_indictts", "real_studio_other"],
}
CONDITIONS = ("clean", "phone", "noise")
LAST = 24
MIN_TRAIN_SEC = 1.0  # windows that are mostly padding teach the probe about padding
LAYERS, Cs = range(1, LAST + 1), (1e-4, 1e-3, 1e-2, 1e-1)


@cache
def cached(split: str, source: str, condition: str) -> dict:
    with np.load(EMB / f"{split}__{source}__{condition}.npz") as z:
        return {k: z[k] for k in z.files}


def load(split: str, sources: list[str], conditions=("clean",), layer: int = LAST, min_sec: float = 0.0):
    """-> (embeddings, clip ids). Clip ids are unique per source and condition."""
    X, clips = [], []
    for s in sources:
        for c in conditions:
            z = cached(split, s, c)
            keep = z["seconds"] >= min_sec
            X.append(z["emb"][keep, layer])
            clips += [f"{z['paths'][i]}|{c}" for i in z["clip"][keep]]
    return np.concatenate(X).astype(np.float64), np.array(clips)


# --- model ---

def fit(real: list[np.ndarray], fake: list[np.ndarray], C: float) -> tuple[np.ndarray, float]:
    """Logistic regression on standardised features, folded back into plain weights.

    Real and fake count equally, and within each side every source counts equally, so
    the source with the most clips does not dominate.
    """
    X = np.concatenate([*real, *fake])
    y = np.r_[np.zeros(sum(map(len, real))), np.ones(sum(map(len, fake)))]
    w = np.concatenate([np.full(len(x), len(X) / 2 / len(side) / len(x)) for side in (real, fake) for x in side])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000).fit((X - mu) / sd, y, sample_weight=w)
    coef = clf.coef_[0] / sd
    return coef, float(clf.intercept_[0] - coef @ mu)


def prob(model: tuple[np.ndarray, float], X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(X @ model[0] + model[1])))


def train_sets(layer: int) -> tuple[dict, dict]:
    """{source: (embeddings, clip ids)} for real speech and for fakes."""
    return ({k: load("train", v, CONDITIONS, layer, MIN_TRAIN_SEC) for k, v in TRAIN_REAL.items()},
            {k: load("train", v, CONDITIONS, layer, MIN_TRAIN_SEC) for k, v in ENGINES.items()})


def fit_without(real: dict, fake: dict, C: float, skip: tuple = ()) -> tuple[np.ndarray, float]:
    return fit([x for k, (x, _) in real.items() if k not in skip],
               [x for k, (x, _) in fake.items() if k not in skip], C)


@cache
def speakers() -> dict[str, str]:
    """{clip path: what must stay in one fold}: the speaker where the corpus names one, else the clip."""
    with open(ROOT / "data" / "corpus" / "manifest.csv", encoding="utf-8") as f:
        return {r["path"]: f"{r['source']}:{r['detail']}" if r["detail"] else r["path"] for r in csv.DictReader(f)}


# --- metrics ---

def eer(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def per_clip(p: np.ndarray, clips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and peak window score of each clip."""
    _, inverse = np.unique(clips, return_inverse=True)
    peak = np.zeros(inverse.max() + 1)
    np.maximum.at(peak, inverse, p)
    return np.bincount(inverse, p) / np.bincount(inverse), peak


def policy(p: np.ndarray, clips: np.ndarray, flag: float, block: float) -> np.ndarray:
    """Per clip: would the API answer FLAG or BLOCK? Same rule as CallVerdict.finalize."""
    mean, peak = per_clip(p, clips)
    return (mean >= flag) | (peak >= block)


def rate(hits: np.ndarray) -> dict:
    """Proportion with a 95% Wilson interval."""
    n, k, z = len(hits), int(hits.sum()), 1.96
    centre = (k + z * z / 2) / (n + z * z)
    half = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return {"hits": k, "clips": n, "rate": k / n, "ci95": [max(0.0, centre - half), min(1.0, centre + half)]}


# --- choosing settings, on the train split only ---

def cross_validate(layer: int, C: float) -> list[dict]:
    """One fold per (real source, engine) pair, scored by a probe trained on neither."""
    real, fake = train_sets(layer)
    folds = []
    for r in real:
        for e in fake:
            model = fit_without(real, fake, C, (r, e))
            p_real, p_fake = prob(model, real[r][0]), prob(model, fake[e][0])
            y, p = np.r_[np.zeros(len(p_real)), np.ones(len(p_fake))], np.r_[p_real, p_fake]
            folds.append({"real": r, "engine": e, "eer": eer(y, p), "auc": float(roc_auc_score(y, p)),
                          "real_clips": per_clip(p_real, real[r][1]), "fake_clips": per_clip(p_fake, fake[e][1])})
    return folds


def select() -> tuple[list[dict], dict]:
    """The setting with the lowest mean EER over the folds."""
    def score(layer, C):
        folds = cross_validate(layer, C)
        return {"layer": layer, "C": C, **{k: float(np.mean([f[k] for f in folds])) for k in ("eer", "auc")}}

    grid = Parallel(n_jobs=4, backend="threading")(delayed(score)(k, C) for k in LAYERS for C in Cs)
    return grid, min(grid, key=lambda g: g["eer"])


def thresholds(layer: int, C: float, folds: int = 5) -> tuple[float, float]:
    """Thresholds for a probe that knows every train source, from speakers it did not hear.

    FLAG is the middle of the range that minimises false alarms + misses on clip means,
    within half a percentage point. BLOCK is the lowest peak score that at most 1% of
    real clips reach. All sources count equally.
    """
    real, fake = train_sets(layer)
    held_out: dict = {k: np.zeros(len(x)) for side in (real, fake) for k, (x, _) in side.items()}
    fold = {k: np.array([zlib.crc32(speakers()[c.split("|")[0]].encode()) % folds for c in clips])
            for side in (real, fake) for k, (_, clips) in side.items()}
    for i in range(folds):
        model = fit([x[fold[k] != i] for k, (x, _) in real.items()], [x[fold[k] != i] for k, (x, _) in fake.items()], C)
        for side in (real, fake):
            for k, (x, _) in side.items():
                held_out[k][fold[k] == i] = prob(model, x[fold[k] == i])
    real_clips = [per_clip(held_out[k], c) for k, (_, c) in real.items()]
    fake_clips = [per_clip(held_out[k], c) for k, (_, c) in fake.items()]

    grid = np.arange(0.01, 1.0, 0.01)
    alarms = np.mean([[np.mean(mean >= t) for t in grid] for mean, _ in real_clips], axis=0)
    misses = np.mean([[np.mean(mean < t) for t in grid] for mean, _ in fake_clips], axis=0)
    cost = alarms + misses
    flag = float(np.median(grid[cost <= cost.min() + 0.005]))
    peaks = np.mean([[np.mean(peak >= t) for t in grid] for _, peak in real_clips], axis=0)
    return round(flag, 2), round(float(grid[(peaks <= 0.01) & (grid >= flag)][0]), 2)


# --- test split ---

def evaluate(models: dict, layer: int, flag: float, block: float) -> dict:
    """`models[name]` is the probe that scores the real source or engine called `name`."""
    out: dict = {}
    for cond in CONDITIONS:
        real = {name: load("test", s, (cond,), layer) for name, s in REAL.items()}
        out[cond] = {"real": {
            name: rate(policy(prob(models[name], x), c, flag, block)) for name, (x, c) in real.items()}, "fake": {}}
        for engine, sources in ENGINES.items():
            x, c = load("test", sources, (cond,), layer)
            fake_means = per_clip(prob(models[engine], x), c)[0]
            real_means = np.concatenate([per_clip(prob(models[engine], rx), rc)[0] for rx, rc in real.values()])
            y = np.r_[np.zeros(len(real_means)), np.ones(len(fake_means))]
            p = np.r_[real_means, fake_means]
            out[cond]["fake"][engine] = {
                **rate(policy(prob(models[engine], x), c, flag, block)),
                "clip_auc_vs_all_real": float(roc_auc_score(y, p)), "clip_eer_vs_all_real": eer(y, p),
            }
    return out


def original_recipe() -> dict:
    """The first version of this project: last layer, FLEURS against MMS-TTS only, clean
    audio, thresholds 0.5 and 0.7."""
    real, _ = load("train", REAL["FLEURS"])
    fake, _ = load("train", ENGINES["MMS-TTS"])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(
        np.concatenate([real, fake]), np.r_[np.zeros(len(real)), np.ones(len(fake))])
    return evaluate(dict.fromkeys([*REAL, *ENGINES], (clf.coef_[0], float(clf.intercept_[0]))), LAST, 0.5, 0.7)


def main() -> None:
    with threadpool_limits(1):  # the grid search runs one fit per core instead
        grid, chosen = select()
        layer, C = chosen["layer"], chosen["C"]
        flag, block = thresholds(layer, C)
        print(f"[select] layer {layer}, C={C}, flag {flag}, block {block}, CV EER {chosen['eer']:.3f}")

        real, fake = train_sets(layer)
        final = fit_without(real, fake, C)
        # Common Voice is never trained on, so the full probe is already "unseen" for it.
        unseen = {k: final if k == "Common Voice" else fit_without(real, fake, C, (k,)) for k in [*REAL, *ENGINES]}
        Probe(final[0], final[1], layer, flag, block).save()

        metrics = {
            "selection": {"chosen": chosen, "flag": flag, "block": block, "grid": grid},
            "original_recipe": original_recipe(),
            "unseen_source": evaluate(unseen, layer, flag, block),
            "shipped_probe": evaluate(dict.fromkeys([*REAL, *ENGINES], final), layer, flag, block),
        }
    out = ROOT / "results" / "metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n")

    for name in ("original_recipe", "unseen_source", "shipped_probe"):
        for cond, r in metrics[name].items():
            cells = [f"{k} {v['hits']}/{v['clips']}" for k, v in r["real"].items()]
            cells += [f"{k} {v['hits']}/{v['clips']} ({v['clip_auc_vs_all_real']:.3f})" for k, v in r["fake"].items()]
            print(f"{name:16s} {cond:6s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
