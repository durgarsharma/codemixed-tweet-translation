from pathlib import Path

import pandas as pd

VALIDATION_CSV = Path(__file__).resolve().parent / "out" / "results" / "lid_validation_sample.csv"

CLASSES = ["english", "hindi", "code_mixed", "no_text", "other"]
ALIASES = {
    "en": "english",
    "eng": "english",
    "english": "english",
    "hi": "hindi",
    "hin": "hindi",
    "hindi": "hindi",
    "cm": "code_mixed",
    "mixed": "code_mixed",
    "code_mixed": "code_mixed",
    "code-mixed": "code_mixed",
    "codemixed": "code_mixed",
    "hinglish": "code_mixed",
    "none": "no_text",
    "no_text": "no_text",
    "notext": "no_text",
    "other": "other",
    "oth": "other",
    "other_script": "other",
    "other_language": "other",
}


def check_path():
    if "PATH/TO" in str(VALIDATION_CSV) or not VALIDATION_CSV.exists():
        raise SystemExit(f"fix VALIDATION_CSV at the top of the script: {VALIDATION_CSV}")


def kappa(table):
    total = table.values.sum()
    observed = sum(table.loc[c, c] for c in CLASSES) / total
    expected = sum(table.loc[c].sum() * table[c].sum() for c in CLASSES) / (total * total)
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def main():
    check_path()
    table = pd.read_csv(VALIDATION_CSV)
    for column in ("lid_class", "manual_class"):
        if column not in table.columns:
            raise SystemExit(f"missing column {column}; columns are {list(table.columns)}")
    total = len(table)
    table["manual_class"] = table["manual_class"].fillna("").astype(str).str.strip().str.lower().map(lambda v: ALIASES.get(v, v))
    blank = int((table["manual_class"] == "").sum())
    unknown = sorted(set(table["manual_class"]) - set(CLASSES) - {""})
    print(f"rows: {total}, not yet labelled: {blank}")
    if unknown:
        raise SystemExit(f"unrecognised manual_class values: {unknown}; allowed: {CLASSES}")
    done = table[table["manual_class"] != ""].copy()
    if done.empty:
        raise SystemExit("no manual labels found; fill manual_class first")

    confusion = pd.crosstab(done["lid_class"], done["manual_class"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    print("\nCONFUSION (rows: rule, columns: your label)")
    print(confusion.to_string())

    rows = []
    for name in CLASSES:
        predicted = int(confusion.loc[name].sum())
        actual = int(confusion[name].sum())
        hit = int(confusion.loc[name, name])
        rows.append(
            {
                "class": name,
                "rule_predicted": predicted,
                "you_labelled": actual,
                "precision": round(hit / predicted, 3) if predicted else float("nan"),
                "recall": round(hit / actual, 3) if actual else float("nan"),
            }
        )
    print("\nPER CLASS")
    print(pd.DataFrame(rows).to_string(index=False))

    agree = float((done["lid_class"] == done["manual_class"]).mean())
    print(f"\nOVERALL agreement: {agree:.3f} on {len(done)} tweets")
    core = done[done["manual_class"] != "other"]
    if len(core) != len(done):
        core_agree = float((core["lid_class"] == core["manual_class"]).mean())
        print(f"agreement excluding your 'other' tweets: {core_agree:.3f} on {len(core)} tweets")
        print(f"tweets you labelled 'other': {len(done) - len(core)}, the rule called them: {done[done['manual_class'] == 'other']['lid_class'].value_counts().to_dict()}")
    print(f"Cohen's kappa: {kappa(confusion):.3f}")

    wrong = done[done["lid_class"] != done["manual_class"]]
    out = VALIDATION_CSV.with_name("lid_validation_disagreements.csv")
    wrong.to_csv(out, index=False)
    print(f"{len(wrong)} disagreements written to {out}")


if __name__ == "__main__":
    main()