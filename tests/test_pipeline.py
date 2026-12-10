"""Unit tests: input validation, the leakage guard, feature correctness, and the rule baseline.

Run with:  python -m pytest -q
These use small made-up tables, so they do not need the real data.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from churn.data import DataValidationError, validate_labels, validate_transactions  # noqa: E402
from churn.evaluate import campaign_profit, classification_metrics, profit_curve  # noqa: E402
from churn.features import FEATURES, build_features  # noqa: E402
from churn.models import RuleBaseline  # noqa: E402


def tx_frame(rows):
    """Build a transactions dataframe from short tuples.

    :param rows: list of (msno, method, days, list_price, paid, auto, tdate, edate, cancel)
    :return: dataframe with the 9 KKBox columns
    """
    cols = ["msno", "payment_method_id", "payment_plan_days", "plan_list_price", "actual_amount_paid",
            "is_auto_renew", "transaction_date", "membership_expire_date", "is_cancel"]
    return pd.DataFrame(rows, columns=cols)


GOOD = [
    ("a", 41, 30, 149, 149, 1, 20170101, 20170201, 0),
    ("a", 41, 30, 149, 149, 1, 20170201, 20170301, 0),
    ("a", 41, 30, 149, 149, 1, 20170301, 20170401, 0),  # in the label month
    ("b", 36, 30, 180, 0, 0, 20170215, 20170317, 0),
    ("b", 36, 30, 180, 0, 0, 20170220, 20170220, 1),
]


def test_valid_input_passes():
    tx, rep = validate_transactions(tx_frame(GOOD))
    assert rep["rows_invalid"] == 0 and rep["rows_out"] == 5 and rep["users"] == 2


def test_missing_column_raises():
    with pytest.raises(DataValidationError, match="missing required column"):
        validate_transactions(tx_frame(GOOD).drop(columns=["is_cancel"]))


def test_empty_file_raises():
    with pytest.raises(DataValidationError):
        validate_transactions(tx_frame([]))


def test_bad_rows_dropped_or_raised():
    bad = GOOD + [("c", 41, 30, 149, -5, 1, 20170201, 20170301, 0),      # negative amount
                  ("d", 41, 30, 149, 149, 1, 20171345, 20170301, 0),     # impossible date
                  ("e", 41, 30, 149, 149, 7, 20170201, 20170301, 0),     # non-binary flag
                  (None, 41, 30, 149, 149, 1, 20170201, 20170301, 0)]    # missing id
    tx, rep = validate_transactions(tx_frame(bad))
    assert rep["rows_invalid"] == 4 and set(tx.msno) == {"a", "b"}
    with pytest.raises(DataValidationError):
        validate_transactions(tx_frame(bad), drop_invalid=False)


def test_duplicates_removed():
    tx, rep = validate_transactions(tx_frame(GOOD + [GOOD[0]]))
    assert rep["rows_duplicate"] == 1


def test_labels_validation():
    with pytest.raises(DataValidationError):
        validate_labels(pd.DataFrame({"msno": ["a", "a"], "is_churn": [0, 1]}))
    with pytest.raises(DataValidationError):
        validate_labels(pd.DataFrame({"msno": ["a"], "is_churn": [2]}))


def test_leakage_guard_ignores_future_transactions():
    tx, _ = validate_transactions(tx_frame(GOOD))
    f = build_features(tx, pd.Timestamp("2017-02-28"))
    # User a's March renewal must be invisible as of Feb 28.
    assert f.loc["a", "n_tx"] == 2
    assert f.loc["a", "days_to_expire"] == 1  # expires 2017-03-01
    # Changing a future row must not change any feature.
    tx2 = tx.copy()
    tx2.loc[tx2.transaction_date > "2017-02-28", "actual_amount_paid"] = 9999
    pd.testing.assert_frame_equal(f, build_features(tx2, pd.Timestamp("2017-02-28")))


def test_feature_values_and_order():
    tx, _ = validate_transactions(tx_frame(GOOD))
    f = build_features(tx, pd.Timestamp("2017-02-28"))
    assert list(f.columns) == FEATURES
    # Same-day ordering: b's latest event is the cancellation.
    assert f.loc["b", "last_is_cancel"] == 1 and f.loc["b", "last_is_free"] == 1
    assert f.loc["a", "tenure_days"] == 58 and f.loc["a", "days_since_last_tx"] == 27


def test_no_history_raises():
    tx, _ = validate_transactions(tx_frame(GOOD))
    with pytest.raises(ValueError, match="no transactions"):
        build_features(tx, pd.Timestamp("2016-01-01"))


def test_rule_baseline():
    X = pd.DataFrame({"last_auto_renew": [1, 0, 1, 1], "last_is_cancel": [0, 0, 1, 0],
                      "days_since_last_tx": [3, 3, 3, 60]})
    assert RuleBaseline.flag(X).tolist() == [0, 1, 1, 1]
    p = RuleBaseline().fit(X, np.array([0, 1, 1, 0])).predict_proba(X)[:, 1]
    assert np.allclose(p, [0, 2 / 3, 2 / 3, 2 / 3])


def test_metrics_and_profit():
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["roc_auc"] == 1.0 and m["tp"] == 2 and m["fp"] == 0
    camp = {"value_of_saved_user_ntd": 100, "offer_cost_ntd": 10, "offer_success_rate": 0.5}
    assert campaign_profit(y, y == 1, camp) == 2 * 0.5 * 100 - 2 * 10
    f, pr = profit_curve(y, np.array([0.1, 0.2, 0.8, 0.9]), camp, n_points=5)
    assert pr[0] == 0 and pr.argmax() == 2  # best to target exactly the top 50%
