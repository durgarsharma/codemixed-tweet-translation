import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUT, RESULTS
from common import norm_label, read_table

ANNOTATOR_1_FILE = Path(__file__).resolve().parent / "data" / "raw" / "annotated_tweets_1.csv"
ANNOTATOR_2_FILE = Path(__file__).resolve().parent / "data" / "raw" / "tweets_for_annotation_2.csv"
ANNOTATOR_3_FILE = Path(__file__).resolve().parent / "data" / "raw" / "annotated_tweets_3.csv"
GOLD_FILE = Path(__file__).resolve().parent / "data" / "raw" / "tweets_gold_standard.csv"
FULL_TABLE = Path(__file__).resolve().parent / "data" / "raw" / "xlm-roberta_results.csv"

ANNOTATION_FILES = {
    "a1": (ANNOTATOR_1_FILE, "annotation"),
    "a2": (ANNOTATOR_2_FILE, "annotator2_sentiment"),
    "a3": (ANNOTATOR_3_FILE, "annotation"),
}


def majority(votes):
    label, count = Counter(votes).most_common(1)[0]
    return label if count >= 2 else None


def check_paths():
    required = {
        "ANNOTATOR_1_FILE": ANNOTATOR_1_FILE,
        "ANNOTATOR_2_FILE": ANNOTATOR_2_FILE,
        "ANNOTATOR_3_FILE": ANNOTATOR_3_FILE,
        "GOLD_FILE": GOLD_FILE,
        "FULL_TABLE": FULL_TABLE,
    }
    missing = [f"{name} = {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        raise SystemExit("file not found:\n  " + "\n  ".join(missing))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-mismatch", action="store_true")
    args = parser.parse_args()

    check_paths()

    gold = read_table(GOLD_FILE)
    gold["gold_existing"] = gold["gold_sentiment"].map(norm_label)
    if gold["tweet_id"].duplicated().any():
        raise SystemExit("duplicate tweet_id in gold file")

    frames = []
    exposure = {}
    for key, (path, column) in ANNOTATION_FILES.items():
        table = read_table(path)
        if table["tweet_id"].duplicated().any():
            raise SystemExit(f"duplicate tweet_id in {path.name}")
        frames.append(table[["tweet_id", column]].rename(columns={column: key}))
        exposure[key] = (
            float(table["translated_content"].notna().mean())
            if "translated_content" in table.columns
            else None
        )

    annotations = frames[0].merge(frames[1], on="tweet_id").merge(frames[2], on="tweet_id")
    for key in ("a1", "a2", "a3"):
        annotations[key] = annotations[key].map(norm_label)

    df = gold[["tweet_id", "athlete_display_name", "raw_content", "gold_existing"]].merge(
        annotations, on="tweet_id", how="inner"
    )
    if len(df) != len(gold):
        raise SystemExit(f"gold has {len(gold)} rows but only {len(df)} have all three annotations")

    votes = df[["a1", "a2", "a3"]].to_numpy()
    df["majority"] = [majority(row) for row in votes]
    df["n_agree"] = [Counter(row).most_common(1)[0][1] for row in votes]
    df["is_tie"] = df["majority"].isna()
    df["gold"] = np.where(df["is_tie"], df["gold_existing"], df["majority"])

    mismatch = df[(~df["is_tie"]) & (df["majority"] != df["gold_existing"])]
    ties = df[df["is_tie"]]

    full = read_table(FULL_TABLE)[["tweet_id", "translated_content"]]
    duplicated = int(full["tweet_id"].duplicated().sum())
    full = full.drop_duplicates("tweet_id").rename(columns={"translated_content": "translated_legacy"})
    df = df.merge(full, on="tweet_id", how="left")
    missing_translation = int(df["translated_legacy"].isna().sum())

    df.to_csv(OUT / "gold.csv", index=False)
    ties.to_csv(RESULTS / "gold_ties.csv", index=False)
    mismatch.to_csv(RESULTS / "gold_mismatch.csv", index=False)

    print(f"gold rows: {len(df)}")
    print(f"label distribution: {df['gold'].value_counts().to_dict()}")
    print(f"full agreement: {int((df['n_agree'] == 3).sum())}, majority only: {int((df['n_agree'] == 2).sum())}, ties: {len(ties)}")
    print(f"majority != stored gold on non-tie rows: {len(mismatch)}")
    print(f"gold rows missing a legacy translation: {missing_translation}")
    print(f"duplicate tweet_id rows in full results table: {duplicated}")
    for key, share in exposure.items():
        print(f"annotation file {key}: share of rows with a translated_content value = {share}")
    print("CHECK: confirm annotators were not shown translated_content while labelling")

    if len(mismatch) and not args.allow_mismatch:
        raise SystemExit("gold labels disagree with recomputed majority vote; see results/gold_mismatch.csv")


if __name__ == "__main__":
    main()