"""Per-user features built from transactions known as of a cutoff date.

Leakage guard: `build_features` drops every transaction dated after
`cutoff` before computing anything. The March 2017 churn labels come from
March renewals, so features for the honest model use cutoff 2017-02-28.
"""
import numpy as np
import pandas as pd

# Decision date: the day before the label month starts (labels cover March 2017).
CUTOFF = pd.Timestamp("2017-02-28")
# Cutoff that also includes the label month. Used only to show the leakage problem.
LEAKY_CUTOFF = pd.Timestamp("2017-03-31")

NUMERIC_FEATURES = [
    "last_plan_days", "last_list_price", "last_amount_paid", "last_discount",
    "last_is_free", "last_auto_renew", "last_is_cancel",
    "days_to_expire", "days_since_last_tx", "tenure_days",
    "n_tx", "n_cancel", "share_auto_renew", "total_paid", "mean_paid",
    "n_payment_methods", "n_plan_lengths", "n_tx_last_90d",
]
CATEGORICAL_FEATURES = ["last_payment_method"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(tx, cutoff=CUTOFF):
    """Aggregate transactions on or before `cutoff` into one row per user.

    :param tx: validated transactions (output of data.validate_transactions)
    :param cutoff: pandas Timestamp; later transactions are ignored
    :return: dataframe indexed by msno with the columns in FEATURES
    """
    cutoff = pd.Timestamp(cutoff)
    hist = tx[tx["transaction_date"] <= cutoff]
    if hist.empty:
        raise ValueError(f"no transactions on or before {cutoff.date()}")

    # Same ordering as the official WSDM labeller: by date; on the same day a
    # subscription comes before its cancellation.
    hist = hist.sort_values(["msno", "transaction_date", "is_cancel", "membership_expire_date"])
    g = hist.groupby("msno", sort=False)
    last = g.tail(1).set_index("msno")
    first_date = g["transaction_date"].min()

    f = pd.DataFrame(index=last.index)
    f["last_plan_days"] = last["payment_plan_days"]
    f["last_list_price"] = last["plan_list_price"]
    f["last_amount_paid"] = last["actual_amount_paid"]
    f["last_discount"] = last["plan_list_price"] - last["actual_amount_paid"]
    f["last_is_free"] = (last["actual_amount_paid"] == 0).astype(int)
    f["last_auto_renew"] = last["is_auto_renew"]
    f["last_is_cancel"] = last["is_cancel"]
    f["days_to_expire"] = (last["membership_expire_date"] - cutoff).dt.days
    f["days_since_last_tx"] = (cutoff - last["transaction_date"]).dt.days
    f["tenure_days"] = (cutoff - first_date).dt.days
    f["n_tx"] = g.size()
    f["n_cancel"] = g["is_cancel"].sum()
    f["share_auto_renew"] = g["is_auto_renew"].mean()
    f["total_paid"] = g["actual_amount_paid"].sum()
    f["mean_paid"] = g["actual_amount_paid"].mean()
    f["n_payment_methods"] = g["payment_method_id"].nunique()
    f["n_plan_lengths"] = g["payment_plan_days"].nunique()
    recent = hist[hist["transaction_date"] > cutoff - pd.Timedelta(days=90)]
    f["n_tx_last_90d"] = recent.groupby("msno").size().reindex(f.index).fillna(0).astype(int)
    f["last_payment_method"] = last["payment_method_id"].astype(int)
    f = f.replace([np.inf, -np.inf], np.nan)
    return f[FEATURES]


def make_dataset(tx, labels, cutoff=CUTOFF):
    """Join features to labels. Keeps only labelled users with history before cutoff.

    :param tx: validated transactions
    :param labels: validated labels (msno, is_churn)
    :param cutoff: feature cutoff date
    :return: tuple (X dataframe, y Series), aligned and indexed by msno
    """
    feats = build_features(tx, cutoff)
    df = feats.join(labels.set_index("msno")["is_churn"], how="inner")
    return df[FEATURES], df["is_churn"].astype(int)
