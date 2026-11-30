import argparse
import re

import pandas as pd

from config import *
from common import load_base, read_table
from models import vader_label

META = re.compile(
    r"(no translation (is )?(needed|required|necessary)|already (entirely |completely |fully )?in english"
    r"|nothing to translate|no need to translate|does not (need|require) translat|^error:|^translation:"
    r"|^here('s| is) the translation|i('m| am) sorry|i apologi[sz]e|i cannot|i can't)",
    re.I,
)


def distribution(labels):
    shares = labels.value_counts(normalize=True).mul(100)
    return {f"pct_{l}": round(float(shares.get(l, 0.0)), 2) for l in LABELS}


def summarise(group):
    row = {
        "n": len(group),
        "empty_pct": round(100 * group["empty"].mean(), 2),
        "identical_to_raw_pct": round(100 * group["same"].mean(), 2),
        "meta_response_pct": round(100 * group["meta"].mean(), 2),
        "mean_len_delta": round(float(group["len_delta"].mean()), 2),
        "vader_flip_pct": round(100 * group["flip"].mean(), 2),
        "flips_when_text_identical": int((group["flip"] & group["same"]).sum()),
        "zero_compound_text_pct": round(100 * (group["text_score"] == 0).mean(), 2),
    }
    row.update({f"raw_{k}": v for k, v in distribution(group["raw_label"]).items()})
    row.update({f"text_{k}": v for k, v in distribution(group["text_label"]).items()})
    return row


def audit_source(name, base, text, lid):
    df = pd.DataFrame({"tweet_id": base["tweet_id"].values, "raw": base["raw_content"].values, "text": list(text)})
    if lid is not None:
        df = df.merge(lid[["tweet_id", "lid_class", "legacy_type"]], on="tweet_id", how="left")
    df["text_s"] = df["text"].fillna("").astype(str)
    df["raw_s"] = df["raw"].fillna("").astype(str)
    df["empty"] = df["text_s"].str.strip() == ""
    df["same"] = df["text_s"].str.strip() == df["raw_s"].str.strip()
    df["meta"] = df["text_s"].str.contains(META)
    df["len_delta"] = df["text_s"].str.len() - df["raw_s"].str.len()
    raw_results = [vader_label(t) for t in df["raw_s"]]
    text_results = [vader_label(t) for t in df["text_s"]]
    df["raw_label"] = [r[0] for r in raw_results]
    df["text_label"] = [r[0] for r in text_results]
    df["text_score"] = [r[1] for r in text_results]
    df["flip"] = df["raw_label"] != df["text_label"]

    rows = [{"source": name, "group": "all", "value": "all", **summarise(df)}]
    for column in ("lid_class", "legacy_type"):
        if column in df.columns:
            for value, group in df.groupby(column):
                rows.append({"source": name, "group": column, "value": value, **summarise(group)})
    transitions = pd.crosstab(df["raw_label"], df["text_label"], margins=True)
    transitions.to_csv(RESULTS / f"audit_transitions_{name}.csv")
    df[df["meta"] | df["empty"]].head(200)[["tweet_id", "raw", "text"]].to_csv(RESULTS / f"audit_flagged_{name}.csv", index=False)
    return rows, transitions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", default=[])
    args = parser.parse_args()

    base = load_base("full")
    total = len(base)
    duplicated = int(base["tweet_id"].duplicated().sum())
    print(f"rows in results table: {total}; unique tweet ids: {base['tweet_id'].nunique()}; duplicate rows: {duplicated}")
    for path, column in ((LEGACY_XLM, "xlm-roberta_original"), (LEGACY_MBERT, "mbert_original")):
        if path.exists():
            table = read_table(path)
            if column in table.columns:
                errors = int((table[column] == "error").sum())
                print(f"{path.name}: rows labelled 'error' (silently neutral in legacy code): {errors}")
    base = base.drop_duplicates("tweet_id").reset_index(drop=True)

    lid_path = OUT / "lid.csv"
    lid = read_table(lid_path).drop_duplicates("tweet_id") if lid_path.exists() else None
    if lid is None:
        print("lid.csv not found; run language_id.py first for stratified numbers")

    rows = []
    sources = {"translated_legacy": base["translated_legacy"]}
    for variant in args.variants:
        table = read_table(OUT / f"texts_{variant}.csv").drop_duplicates("tweet_id")
        merged = base[["tweet_id"]].merge(table, on="tweet_id", how="left")
        sources[variant] = merged["text"]
    for name, text in sources.items():
        source_rows, transitions = audit_source(name, base, text, lid)
        rows.extend(source_rows)
        print(f"\nVADER label transitions raw -> {name}")
        print(transitions.to_string())

    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "audit_translations.csv", index=False)
    print("\nsummary")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
