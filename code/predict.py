import argparse

from config import *
from common import load_base, resolve_texts, save_pred, sha256_file
from models import predict_system, system_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True)
    parser.add_argument("--base", choices=["gold", "full"], default="gold")
    parser.add_argument("--text-source", default="raw_content")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    base = load_base(args.base)
    table = resolve_texts(base, args.text_source)
    labels, scores, info = predict_system(args.system, table["text"].tolist(), args.revision)
    label = args.label or system_label(args.system)
    path = save_pred(
        label,
        args.variant,
        table["tweet_id"],
        labels,
        scores,
        base=args.base,
        text_source=args.text_source,
        **info,
    )
    counts = {l: labels.count(l) for l in LABELS}
    print(f"wrote {path} ({len(labels)} rows) {counts}")


if __name__ == "__main__":
    main()
