import re
from pathlib import Path

import pandas as pd

GOLD_LLM = Path(__file__).resolve().parent / "out" / "gold_llm.csv"

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")

SOURCES = {
    "trans_legacy_strip": "translated_legacy",
    "trans_claude_strip": "trans_claude",
    "trans_openai_strip": "trans_openai",
}


def strip_noise(text):
    text = URL.sub(" ", str(text))
    text = MENTION.sub(" ", text)
    text = text.replace("#", " ")
    return " ".join(text.split())


def main():
    if not GOLD_LLM.exists():
        raise SystemExit(f"fix GOLD_LLM at the top of the script: {GOLD_LLM}")
    gold = pd.read_csv(GOLD_LLM)
    for target, source in SOURCES.items():
        if source not in gold.columns:
            raise SystemExit(f"missing column {source}; columns are {list(gold.columns)}")
        gold[target] = gold[source].map(strip_noise)
        empty = int((gold[target] == "").sum())
        changed = int((gold[target] != gold[source].map(lambda s: " ".join(str(s).split()))).sum())
        print(f"{target}: changed {changed} of {len(gold)}, now empty {empty}")
        if empty:
            gold.loc[gold[target] == "", target] = gold.loc[gold[target] == "", "raw_strip"] if "raw_strip" in gold.columns else gold.loc[gold[target] == "", source]
    gold.to_csv(GOLD_LLM, index=False)
    print("columns now:", list(gold.columns))
    print("wrote", GOLD_LLM)


if __name__ == "__main__":
    main()