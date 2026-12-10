"""Score subscribers for churn risk with the trained model.

Usage:
    python scripts/predict.py --transactions path/to/transactions.csv --as-of 2017-02-28 --out scores.csv

The input must have the 9 KKBox transaction columns (see churn/data.py).
Invalid rows are dropped and counted; missing columns, an empty file, or an
as-of date with no history all stop the script with a clear error message.
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from churn.data import DataValidationError, validate_transactions  # noqa: E402
from churn.features import build_features  # noqa: E402


def score(tx_raw, bundle, as_of):
    """Validate transactions, build features as of `as_of`, and score each user.

    :param tx_raw: raw transactions dataframe
    :param bundle: dict saved by run_pipeline.py (model, features, threshold)
    :param as_of: decision date; only transactions on or before it are used
    :return: tuple (scores dataframe, data-quality report dict)
    """
    tx, report = validate_transactions(tx_raw, drop_invalid=True)
    feats = build_features(tx, pd.Timestamp(as_of))
    p = bundle["model"].predict_proba(feats[bundle["features"]])[:, 1]
    out = pd.DataFrame({"msno": feats.index, "churn_probability": p.round(5),
                        "send_offer": (p >= bundle["threshold"]).astype(int)})
    return out.sort_values("churn_probability", ascending=False), report


def main():
    """Command-line entry point.

    :return: process exit code (0 = success, 1 = input error)
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transactions", required=True)
    ap.add_argument("--as-of", default="2017-02-28", help="decision date, YYYY-MM-DD")
    ap.add_argument("--model", default=str(ROOT / "results" / "model.joblib"))
    ap.add_argument("--out", default="scores.csv")
    a = ap.parse_args()
    try:
        as_of = pd.Timestamp(a.as_of)
        if not Path(a.model).exists():
            raise FileNotFoundError(f"model file {a.model} not found; run scripts/run_pipeline.py first")
        bundle = joblib.load(a.model)
        scores, report = score(pd.read_csv(a.transactions), bundle, as_of)
    except (DataValidationError, FileNotFoundError, ValueError, pd.errors.EmptyDataError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    scores.to_csv(a.out, index=False)
    print(f"scored {len(scores):,} users ({report['rows_invalid']} invalid rows dropped) -> {a.out}")
    print(f"{int(scores.send_offer.sum()):,} users flagged for a retention offer (threshold {bundle['threshold']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
