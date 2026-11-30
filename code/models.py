import re
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import *
from common import clean_text, norm_label

_VADER = None


def vader_label(text):
    global _VADER
    if _VADER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        _VADER = SentimentIntensityAnalyzer()
    value = "" if pd.isna(text) else str(text)
    score = _VADER.polarity_scores(value)["compound"]
    if score >= VADER_THRESHOLD:
        return "positive", score
    if score <= -VADER_THRESHOLD:
        return "negative", score
    return "neutral", score


def resolve_encoder(spec):
    if spec in ENCODERS:
        return ENCODERS[spec]["hf_id"], ENCODERS[spec]["mapper"]
    if spec.startswith("path:"):
        return spec[len("path:"):], "names"
    raise ValueError(f"unknown system: {spec}")


def system_label(spec):
    if spec.startswith("path:"):
        return Path(spec[len("path:"):]).name
    return spec


def map_label(mapper, raw):
    text = str(raw).strip().lower()
    if mapper == "stars":
        match = re.match(r"^(\d)\s*star", text)
        if not match:
            raise ValueError(f"unexpected star label: {raw!r}")
        stars = int(match.group(1))
        if stars <= 2:
            return "negative"
        if stars == 3:
            return "neutral"
        return "positive"
    return norm_label(text)


def load_pipeline(model, revision=None):
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "sentiment-analysis",
        model=model,
        revision=revision,
        device=device,
        max_length=MAX_LENGTH,
        truncation=True,
    ), device


def run_pipeline(pipe, mapper, texts, batch_size=BATCH_SIZE):
    labels, scores, raws = [], [], []
    for start in tqdm(range(0, len(texts), batch_size), desc="inference"):
        for output in pipe(texts[start:start + batch_size]):
            if isinstance(output, list):
                output = output[0]
            raws.append(output["label"])
            labels.append(map_label(mapper, output["label"]))
            scores.append(float(output["score"]))
    return labels, scores, raws


def predict_system(spec, texts, revision=None):
    if spec == "vader":
        results = [vader_label(t) for t in texts]
        return [r[0] for r in results], [r[1] for r in results], {"kind": "vader"}
    model, mapper = resolve_encoder(spec)
    pipe, device = load_pipeline(model, revision)
    cleaned = [clean_text(t) for t in texts]
    labels, scores, raws = run_pipeline(pipe, mapper, cleaned)
    info = {
        "kind": "hf",
        "model": model,
        "mapper": mapper,
        "revision_requested": revision,
        "commit_hash": getattr(pipe.model.config, "_commit_hash", None),
        "device": device,
        "raw_label_counts": dict(Counter(raws)),
    }
    return labels, scores, info