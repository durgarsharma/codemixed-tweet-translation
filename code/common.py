import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from config import *

LABEL_ALIASES = {
    "positive": "positive",
    "pos": "positive",
    "negative": "negative",
    "neg": "negative",
    "neutral": "neutral",
    "neu": "neutral",
}
METRICS = ["acc", "f1_macro", "f1_weighted", "f1_pos", "f1_neu", "f1_neg"]
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "statsmodels",
    "vaderSentiment",
    "torch",
    "transformers",
    "huggingface_hub",
    "tokenizers",
    "anthropic",
    "openai",
    "tqdm",
]


def norm_label(value):
    key = str(value).strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"unrecognised sentiment label: {value!r}")
    return LABEL_ALIASES[key]


def has_devanagari(text):
    return bool(DEVANAGARI.search(str(text)))


def read_table(path):
    df = pd.read_csv(path, dtype={"tweet_id": str})
    if "tweet_id" in df.columns:
        df["tweet_id"] = df["tweet_id"].astype(str).str.strip()
    return df


def load_base(name):
    if name == "gold":
        return read_table(OUT / "gold.csv")
    if name == "full":
        df = read_table(FULL_TABLE)
        keep = [
            c
            for c in [
                "tweet_id",
                "username",
                "raw_content",
                "athlete_name",
                "athlete_display_name",
                "translated_content",
            ]
            if c in df.columns
        ]
        return df[keep].rename(columns={"translated_content": "translated_legacy"})
    raise ValueError(name)


def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).replace("\r", " ").replace("\n", " ")


def resolve_texts(base, source):
    if source in base.columns:
        return base[["tweet_id", source]].rename(columns={source: "text"}).reset_index(drop=True)
    for candidate in (OUT / f"texts_{source}.csv", Path(source)):
        if candidate.exists():
            table = read_table(candidate)[["tweet_id", "text"]].drop_duplicates("tweet_id")
            merged = base[["tweet_id"]].merge(table, on="tweet_id", how="left")
            missing = int(merged["text"].isna().sum())
            if missing:
                raise ValueError(f"{missing} tweets have no text in {candidate}")
            return merged.reset_index(drop=True)
    raise FileNotFoundError(f"text source not found: {source}")


def encode(labels):
    return np.array([LABEL_TO_ID[norm_label(v)] for v in labels], dtype=np.int64)


def metrics_from_counts(cm):
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(-1)
    predicted = cm.sum(-2)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    total = support.sum(-1)
    return {
        "acc": tp.sum(-1) / total,
        "f1_macro": f1.mean(-1),
        "f1_weighted": (f1 * support).sum(-1) / total,
        "f1_pos": f1[..., 0],
        "f1_neu": f1[..., 1],
        "f1_neg": f1[..., 2],
    }


def point_metrics(y, p):
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    return {k: float(v) for k, v in metrics_from_counts(cm).items()}


def bootstrap_metrics(y, preds, n_boot=N_BOOT, seed=SEED, chunk=250):
    n = len(y)
    rng = np.random.default_rng(seed)
    joints = {name: y * 3 + p for name, p in preds.items()}
    collected = {name: {m: [] for m in METRICS} for name in preds}
    cells = np.arange(9)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        for name, joint in joints.items():
            sampled = joint[idx]
            counts = (sampled[:, :, None] == cells).sum(axis=1).reshape(b, 3, 3)
            result = metrics_from_counts(counts)
            for metric in METRICS:
                collected[name][metric].append(result[metric])
        done += b
    return {
        name: {m: np.concatenate(parts) for m, parts in metrics.items()}
        for name, metrics in collected.items()
    }


def percentile_ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_counts(correct_a, correct_b):
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    return int((a & ~b).sum()), int((~a & b).sum())


def mcnemar_p(n10, n01):
    n = n10 + n01
    if n == 0:
        return {"stat": 0.0, "p_chi2": 1.0, "p_exact": 1.0}
    stat = (abs(n10 - n01) - 1) ** 2 / n
    return {
        "stat": float(stat),
        "p_chi2": float(chi2.sf(stat, 1)),
        "p_exact": float(binomtest(min(n10, n01), n, 0.5).pvalue),
    }


def legacy_rule_p(n10, n01):
    result = mcnemar_p(n10, n01)
    return result["p_exact"] if min(n10, n01) < 25 else result["p_chi2"]


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def sha256_file(path, block=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(block)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def package_versions():
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return None


def write_meta(path, **info):
    path = Path(path)
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "seed": SEED,
        "file": path.name,
        **info,
    }
    target = path.with_suffix(".meta.json")
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, default=str)
    return target


def pred_path(system, variant):
    return OUT / f"pred_{system}__{variant}.csv"


def save_pred(system, variant, ids, labels, scores=None, **meta):
    df = pd.DataFrame({"tweet_id": list(ids), "pred": list(labels)})
    if scores is not None:
        df["score"] = list(scores)
    path = pred_path(system, variant)
    df.to_csv(path, index=False)
    write_meta(path, system=system, variant=variant, n=len(df), **meta)
    return path


def load_preds(pattern=None):
    found = {}
    for path in sorted(OUT.glob("pred_*.csv")):
        name = path.stem[len("pred_"):]
        if "__" not in name:
            continue
        if pattern and not re.search(pattern, name):
            continue
        found[name] = read_table(path)
    return found
