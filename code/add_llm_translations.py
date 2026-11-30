import json
from pathlib import Path

import pandas as pd

GOLD_CSV = Path(__file__).resolve().parent / "out" / "gold.csv"
OPENAI_FOLDER = Path(__file__).resolve().parent / "data" / "raw" / "translated files"
ANTHROPIC_FOLDER = Path(__file__).resolve().parent / "data" / "raw" / "translated files"
OUTPUT_CSV = Path(__file__).resolve().parent / "out" / "gold_llm.csv"

PLACEHOLDER = "already entirely in English"


def check_paths():
    bad = [str(p) for p in (GOLD_CSV, OPENAI_FOLDER, ANTHROPIC_FOLDER) if "PATH/TO" in str(p) or not p.exists()]
    if bad:
        raise SystemExit("fix these paths at the top of the script:\n  " + "\n  ".join(bad))


def read_folder(folder, name_filter):
    found = {}
    for path in sorted(folder.rglob("*.json")):
        if name_filter not in path.name.lower():
            continue
        with open(path, "r", encoding="utf-8") as handle:
            tweets = json.load(handle)
        if not isinstance(tweets, list):
            continue
        for tweet in tweets:
            tweet_id = tweet.get("tweet_id") or tweet.get("tweet id")
            text = tweet.get("translated_content")
            if tweet_id is None:
                continue
            found[str(tweet_id).strip()] = text
    return found


def build_column(gold, translations, name):
    values = []
    stats = {"missing_id": 0, "empty": 0, "error": 0, "placeholder": 0, "used": 0}
    for tweet_id, raw in zip(gold["tweet_id"].astype(str), gold["raw_content"].astype(str)):
        if tweet_id not in translations:
            stats["missing_id"] += 1
            values.append(raw)
            continue
        text = translations[tweet_id]
        if text is None or not str(text).strip():
            stats["empty"] += 1
            values.append(raw)
            continue
        text = " ".join(str(text).split())
        if text.startswith("Error:"):
            stats["error"] += 1
            values.append(raw)
            continue
        if PLACEHOLDER in text:
            stats["placeholder"] += 1
            values.append(raw)
            continue
        stats["used"] += 1
        values.append(text)
    gold[name] = values
    print(name, stats)
    return stats


def main():
    check_paths()
    gold = pd.read_csv(GOLD_CSV)
    if "raw_content" not in gold.columns or "tweet_id" not in gold.columns:
        raise SystemExit("gold.csv needs tweet_id and raw_content columns")
    openai = read_folder(OPENAI_FOLDER, "openai")
    anthropic = read_folder(ANTHROPIC_FOLDER, "anthropic")
    print("openai ids:", len(openai), "anthropic ids:", len(anthropic))
    build_column(gold, openai, "trans_openai")
    build_column(gold, anthropic, "trans_claude")
    gold["trans_openai_same_as_legacy"] = (gold["trans_openai"].map(lambda s: " ".join(str(s).split())) == gold["translated_legacy"].map(lambda s: " ".join(str(s).split())))
    gold["trans_claude_same_as_legacy"] = (gold["trans_claude"].map(lambda s: " ".join(str(s).split())) == gold["translated_legacy"].map(lambda s: " ".join(str(s).split())))
    print("gold rows:", len(gold))
    print("openai identical to legacy:", int(gold["trans_openai_same_as_legacy"].sum()))
    print("claude identical to legacy:", int(gold["trans_claude_same_as_legacy"].sum()))
    gold = gold.drop(columns=["trans_openai_same_as_legacy", "trans_claude_same_as_legacy"])
    gold.to_csv(OUTPUT_CSV, index=False)
    print("wrote", OUTPUT_CSV)


if __name__ == "__main__":
    main()