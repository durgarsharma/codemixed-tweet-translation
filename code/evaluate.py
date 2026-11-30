import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from config import *
from common import (
    bootstrap_metrics,
    encode,
    has_devanagari,
    holm,
    legacy_rule_p,
    load_preds,
    mcnemar_counts,
    mcnemar_p,
    norm_label,
    percentile_ci,
    point_metrics,
    read_table,
)
from models import vader_label

LEGACY_XLM = Path(__file__).resolve().parent / "data" / "raw" / "xlm-roberta_results.csv"
LEGACY_MBERT = Path(__file__).resolve().parent / "data" / "raw" / "mbert_results.csv"
GOLD_CSV = OUT / "gold.csv"
LID_CSV = OUT / "lid.csv"


def check_paths():
    required = {"LEGACY_XLM": LEGACY_XLM, "LEGACY_MBERT": LEGACY_MBERT, "GOLD_CSV": GOLD_CSV}
    missing = [f"{name} = {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        raise SystemExit("file not found:\n  " + "\n  ".join(missing))

EXPECTED_TABLE5 = {
    "xlmr__raw@orig": (0.550, 0.591, 0.542, 0.349, 0.692),
    "mbert__raw@orig": (0.624, 0.590, 0.560, 0.075, 0.742),
    "vader__trans_legacy@orig": (0.566, 0.589, 0.585, 0.342, 0.654),
    "vader__raw@orig": (0.508, 0.543, 0.571, 0.305, 0.580),
}
EXPECTED_P = {
    ("xlmr__raw@orig", "mbert__raw@orig"): 0.010321,
    ("vader__trans_legacy@orig", "xlmr__raw@orig"): 0.597746,
    ("vader__trans_legacy@orig", "mbert__raw@orig"): 0.046052,
    ("vader__raw@orig", "vader__trans_legacy@orig"): 0.000002,
}
EXPECTED_TABLE6 = {
    "xlmr__raw@orig": (0.589, 0.605),
    "mbert__raw@orig": (0.601, 0.509),
    "vader__trans_legacy@orig": (0.594, 0.571),
}


def legacy_systems(gold):
    xlm = read_table(LEGACY_XLM).drop_duplicates("tweet_id").set_index("tweet_id")
    mbert = read_table(LEGACY_MBERT).drop_duplicates("tweet_id").set_index("tweet_id")
    ids = gold["tweet_id"].tolist()
    missing = [i for i in ids if i not in xlm.index or i not in mbert.index]
    if missing:
        raise SystemExit(f"{len(missing)} gold tweets missing from legacy result files")
    return {
        "xlmr__raw@orig": [norm_label(xlm.loc[i, "xlm-roberta_sentiment"]) for i in ids],
        "mbert__raw@orig": [norm_label(mbert.loc[i, "mbert_sentiment"]) for i in ids],
        "vader__trans_legacy@orig": [vader_label(xlm.loc[i, "translated_content"])[0] for i in ids],
        "vader__raw@orig": [vader_label(t)[0] for t in gold["raw_content"]],
    }


def collect_systems(gold, args):
    labels = {}
    if args.legacy or args.repro_check:
        labels.update(legacy_systems(gold))
    for name, table in load_preds(args.systems).items():
        merged = gold[["tweet_id"]].merge(table, on="tweet_id", how="left")
        if merged["pred"].isna().any():
            raise SystemExit(f"{name} has no prediction for {int(merged['pred'].isna().sum())} gold tweets")
        labels[name] = merged["pred"].tolist()
    if not labels:
        raise SystemExit("no systems found; run predict.py / translate.py or pass --legacy")
    y = encode(gold["gold"])
    return y, {name: encode(values) for name, values in labels.items()}


def attach_strata(gold):
    gold = gold.copy()
    gold["legacy_cm"] = ["cm" if has_devanagari(t) else "en" for t in gold["raw_content"]]
    lid_path = LID_CSV
    if lid_path.exists():
        lid = read_table(lid_path).drop_duplicates("tweet_id")[["tweet_id", "lid_class"]]
        gold = gold.merge(lid, on="tweet_id", how="left")
    return gold


def overall_table(y, P, boots):
    rows = []
    for name, p in P.items():
        row = {"system": name, "n": len(y)}
        row.update({k: round(v, 4) for k, v in point_metrics(y, p).items()})
        for metric in ("acc", "f1_macro", "f1_weighted", "f1_neu"):
            lo, hi = percentile_ci(boots[name][metric])
            row[f"{metric}_lo"] = round(lo, 4)
            row[f"{metric}_hi"] = round(hi, 4)
        shares = np.bincount(p, minlength=3) / len(p)
        row["pred_pos"], row["pred_neu"], row["pred_neg"] = (round(float(s), 4) for s in shares)
        rows.append(row)
    return pd.DataFrame(rows)


def strata_table(gold, y, P, column, n_boot):
    rows = []
    for value in sorted(gold[column].dropna().unique(), key=str):
        mask = (gold[column] == value).to_numpy()
        if mask.sum() < 10:
            continue
        ys = y[mask]
        Ps = {k: v[mask] for k, v in P.items()}
        boots = bootstrap_metrics(ys, Ps, n_boot, SEED)
        for name, p in Ps.items():
            row = {"stratum": column, "value": value, "n": int(mask.sum()), "system": name}
            row.update({k: round(v, 4) for k, v in point_metrics(ys, p).items()})
            for metric in ("acc", "f1_macro", "f1_weighted"):
                lo, hi = percentile_ci(boots[name][metric])
                row[f"{metric}_lo"] = round(lo, 4)
                row[f"{metric}_hi"] = round(hi, 4)
            rows.append(row)
    return pd.DataFrame(rows)


def pairwise_table(y, P, boots):
    rows = []
    for a, b in itertools.combinations(P, 2):
        n10, n01 = mcnemar_counts(P[a] == y, P[b] == y)
        test = mcnemar_p(n10, n01)
        row = {
            "a": a,
            "b": b,
            "only_a_correct": n10,
            "only_b_correct": n01,
            "mcnemar_stat": round(test["stat"], 4),
            "p_chi2_cc": test["p_chi2"],
            "p_exact": test["p_exact"],
            "p_legacy_rule": legacy_rule_p(n10, n01),
        }
        for metric in ("acc", "f1_macro"):
            diff = boots[a][metric] - boots[b][metric]
            lo, hi = percentile_ci(diff)
            row[f"{metric}_diff"] = round(point_metrics(y, P[a])[metric] - point_metrics(y, P[b])[metric], 4)
            row[f"{metric}_diff_lo"] = round(lo, 4)
            row[f"{metric}_diff_hi"] = round(hi, 4)
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        table["p_exact_holm"] = holm(table["p_exact"])
        table["p_chi2_cc_holm"] = holm(table["p_chi2_cc"])
    return table


def factorial_table(overall):
    split = overall["system"].str.split("__", n=1, expand=True)
    frame = overall.assign(classifier=split[0], variant=split[1])
    return {
        metric: frame.pivot(index="variant", columns="classifier", values=metric)
        for metric in ("f1_macro", "acc", "f1_neu")
    }


def rerun_agreement(P):
    lines = []
    for name in P:
        if name.endswith("@orig"):
            rerun = name[: -len("@orig")]
            if rerun in P:
                lines.append((name, rerun, float((P[name] == P[rerun]).mean())))
    return lines


def repro_check(gold):
    systems = legacy_systems(gold)
    y = encode(gold["gold"])
    passed = True
    print("\nREPRODUCTION CHECK: Table 5")
    for name, expected in EXPECTED_TABLE5.items():
        p = encode(systems[name])
        got = (
            round(accuracy_score(y, p), 3),
            round(f1_score(y, p, labels=[0, 1, 2], average="weighted", zero_division=0), 3),
            *[round(v, 3) for v in f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)],
        )
        ok = got == expected
        passed &= ok
        print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got} expected {expected}")
    print("REPRODUCTION CHECK: McNemar p-values (legacy rule)")
    encoded = {k: encode(v) for k, v in systems.items()}
    for (a, b), expected in EXPECTED_P.items():
        n10, n01 = mcnemar_counts(encoded[a] == y, encoded[b] == y)
        got = round(legacy_rule_p(n10, n01), 6)
        ok = got == expected
        passed &= ok
        print(f"  {'PASS' if ok else 'FAIL'} {a} vs {b}: discordant {n10}/{n01}, p={got} expected {expected}")
    print("REPRODUCTION CHECK: Table 6 (English F1, code-mixed F1 by Devanagari presence)")
    cm_mask = np.array([has_devanagari(t) for t in gold["raw_content"]])
    print(f"  code-mixed n={int(cm_mask.sum())} english n={int((~cm_mask).sum())} (paper: 60 / 438)")
    passed &= int(cm_mask.sum()) == 60
    for name, (exp_en, exp_cm) in EXPECTED_TABLE6.items():
        p = encoded[name]
        got_en = round(f1_score(y[~cm_mask], p[~cm_mask], labels=[0, 1, 2], average="weighted", zero_division=0), 3)
        got_cm = round(f1_score(y[cm_mask], p[cm_mask], labels=[0, 1, 2], average="weighted", zero_division=0), 3)
        ok = (got_en, got_cm) == (exp_en, exp_cm)
        passed &= ok
        print(f"  {'PASS' if ok else 'FAIL'} {name}: got ({got_en}, {got_cm}) expected ({exp_en}, {exp_cm})")
    print("REPRODUCTION CHECK:", "ALL PASS" if passed else "FAILURES PRESENT")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--repro-check", action="store_true")
    parser.add_argument("--systems", default=None)
    parser.add_argument("--boot", type=int, default=N_BOOT)
    parser.add_argument("--strata", default="legacy_cm,lid_class")
    args = parser.parse_args()

    check_paths()
    gold = attach_strata(read_table(GOLD_CSV))
    ok = True
    if args.repro_check:
        ok = repro_check(gold)

    y, P = collect_systems(gold, args)
    boots = bootstrap_metrics(y, P, args.boot, SEED)

    overall = overall_table(y, P, boots)
    overall.to_csv(RESULTS / "overall.csv", index=False)
    print(f"\nOVERALL (95% paired bootstrap CIs, B={args.boot})")
    print(overall.to_string(index=False))

    for column in [c for c in args.strata.split(",") if c in gold.columns]:
        table = strata_table(gold, y, P, column, args.boot)
        table.to_csv(RESULTS / f"strata_{column}.csv", index=False)
        print(f"\nSTRATA by {column}")
        print(table[["value", "n", "system", "acc", "f1_macro", "f1_macro_lo", "f1_macro_hi", "f1_weighted"]].to_string(index=False))

    pairs = pairwise_table(y, P, boots)
    pairs.to_csv(RESULTS / "pairwise.csv", index=False)
    print("\nPAIRWISE McNemar (Holm over all listed pairs) and paired-bootstrap differences")
    print(pairs.to_string(index=False))

    for metric, grid in factorial_table(overall).items():
        grid.to_csv(RESULTS / f"factorial_{metric}.csv")
        print(f"\nFACTORIAL {metric} (rows: text variant, columns: classifier)")
        print(grid.round(3).to_string())

    for legacy, rerun, agreement in rerun_agreement(P):
        print(f"\nlegacy vs rerun agreement: {legacy} vs {rerun} = {agreement:.4f}")

    if args.repro_check and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
