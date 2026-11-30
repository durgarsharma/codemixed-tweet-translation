import pandas as pd

from config import *

DATA_DIR = FULL_TABLE.parent
XLM_IN = DATA_DIR / "xlm-roberta_results.csv"
MBERT_IN = DATA_DIR / "mbert_results.csv"
XLM_OUT = DATA_DIR / "xlm-roberta_results_clean.csv"
MBERT_OUT = DATA_DIR / "mbert_results_clean.csv"


def main():
    xlm = pd.read_csv(XLM_IN, dtype={"tweet_id": str})
    mbert = pd.read_csv(MBERT_IN, dtype={"tweet_id": str})
    xlm["tweet_id"] = xlm["tweet_id"].str.strip()
    mbert["tweet_id"] = mbert["tweet_id"].str.strip()
    missing = xlm["athlete_display_name"].isna() | (xlm["athlete_display_name"].astype(str).str.strip() == "")
    removed = xlm[missing]
    print(f"rows in table: {len(xlm)}; without athlete label: {len(removed)}")
    cols = [c for c in ("tweet_id", "username", "athlete_name", "athlete_display_name", "raw_content") if c in removed.columns]
    removed[cols].to_csv(RESULTS / "removed_unlabelled_tweets.csv", index=False)
    print(removed[cols].to_string(index=False, max_colwidth=70))

    gold_path = OUT / "gold.csv"
    if gold_path.exists():
        gold_ids = set(pd.read_csv(gold_path, dtype={"tweet_id": str})["tweet_id"].str.strip())
        overlap = gold_ids & set(removed["tweet_id"])
        print(f"\nremoved tweets that are in the gold set: {len(overlap)}")
        if overlap:
            raise SystemExit("some removed tweets are in the gold set; stop and check")

    keep = set(xlm.loc[~missing, "tweet_id"])
    xlm_clean = xlm[~missing].drop_duplicates("tweet_id")
    mbert_clean = mbert[mbert["tweet_id"].isin(keep)].drop_duplicates("tweet_id")
    xlm_clean.to_csv(XLM_OUT, index=False)
    mbert_clean.to_csv(MBERT_OUT, index=False)
    print(f"\nwrote {XLM_OUT.name}: {len(xlm_clean)} rows")
    print(f"wrote {MBERT_OUT.name}: {len(mbert_clean)} rows")
if __name__ == "__main__":
    main()