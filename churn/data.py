"""Loading and validating the KKBox churn data.

Every loader checks the schema and values before returning. Bad input fails
loudly with a clear message instead of quietly producing wrong features.
"""
from pathlib import Path

import pandas as pd

TX_COLUMNS = [
    "msno", "payment_method_id", "payment_plan_days", "plan_list_price",
    "actual_amount_paid", "is_auto_renew", "transaction_date",
    "membership_expire_date", "is_cancel",
]
LABEL_COLUMNS = ["msno", "is_churn"]
INT_TX_COLUMNS = TX_COLUMNS[1:]


class DataValidationError(ValueError):
    """Raised when an input file does not match the expected schema."""


def _resolve(path):
    """Return an existing path, also trying a `.gz` suffix.

    :param path: path to a CSV file, with or without the `.gz` suffix
    :return: a Path that exists on disk
    """
    p = Path(path)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(
        f"Could not find {p} or {gz}. See README.md, section 'Data', for how to get the files."
    )


def _check_columns(df, required, name):
    """Raise DataValidationError if required columns are missing.

    :param df: dataframe to check
    :param required: list of column names that must be present
    :param name: human-readable name of the file, used in error messages
    :return: None
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name} is missing required column(s): {missing}")


def validate_transactions(tx, drop_invalid=True):
    """Check types and values of a transactions table.

    Rows with unparseable dates, missing user ids, negative amounts or
    non-binary flags are invalid. With drop_invalid=True they are dropped
    (and counted); otherwise an error is raised.

    :param tx: raw transactions dataframe
    :param drop_invalid: drop bad rows (True) or raise on any bad row (False)
    :return: tuple (clean dataframe, dict of data-quality counts)
    """
    _check_columns(tx, TX_COLUMNS, "transactions")
    if tx.empty:
        raise DataValidationError("transactions file has no rows")
    tx = tx[TX_COLUMNS].copy()
    report = {"rows_in": int(len(tx))}

    for c in INT_TX_COLUMNS:
        tx[c] = pd.to_numeric(tx[c], errors="coerce")
    tx["msno"] = tx["msno"].astype("string").str.strip()

    tdate = pd.to_datetime(tx["transaction_date"].astype("Int64").astype("string"),
                           format="%Y%m%d", errors="coerce")
    edate = pd.to_datetime(tx["membership_expire_date"].astype("Int64").astype("string"),
                           format="%Y%m%d", errors="coerce")

    bad = (
        tx["msno"].isna() | (tx["msno"] == "")
        | tx[INT_TX_COLUMNS].isna().any(axis=1)
        | tdate.isna() | edate.isna()
        | (tx["payment_plan_days"] < 0) | (tx["plan_list_price"] < 0)
        | (tx["actual_amount_paid"] < 0)
        | ~tx["is_auto_renew"].isin([0, 1]) | ~tx["is_cancel"].isin([0, 1])
    )
    report["rows_invalid"] = int(bad.sum())
    if bad.any() and not drop_invalid:
        raise DataValidationError(f"{int(bad.sum())} invalid transaction rows; first:\n{tx[bad].head()}")

    tx = tx[~bad].copy()
    tx["transaction_date"] = tdate[~bad]
    tx["membership_expire_date"] = edate[~bad]
    for c in INT_TX_COLUMNS:
        if c not in ("transaction_date", "membership_expire_date"):
            tx[c] = tx[c].astype("int64")

    before = len(tx)
    tx = tx.drop_duplicates()
    report["rows_duplicate"] = int(before - len(tx))
    report["rows_out"] = int(len(tx))
    report["users"] = int(tx["msno"].nunique())
    if tx.empty:
        raise DataValidationError("no valid transaction rows left after validation")
    return tx, report


def validate_labels(labels):
    """Check that labels are unique per user and binary.

    :param labels: raw labels dataframe with columns msno, is_churn
    :return: clean labels dataframe
    """
    _check_columns(labels, LABEL_COLUMNS, "labels")
    labels = labels[LABEL_COLUMNS].copy()
    labels["msno"] = labels["msno"].astype("string").str.strip()
    labels["is_churn"] = pd.to_numeric(labels["is_churn"], errors="coerce")
    if not labels["is_churn"].dropna().isin([0, 1]).all() or labels["is_churn"].isna().any():
        raise DataValidationError("is_churn must contain only 0/1 values")
    if labels["msno"].duplicated().any():
        raise DataValidationError(f"{int(labels['msno'].duplicated().sum())} duplicate user ids in labels")
    labels["is_churn"] = labels["is_churn"].astype("int8")
    return labels


def load_transactions(path, drop_invalid=True):
    """Read and validate a transactions CSV (plain or gzipped).

    :param path: path to transactions_v2.csv (or .csv.gz)
    :param drop_invalid: drop bad rows (True) or raise (False)
    :return: tuple (clean dataframe, data-quality report dict)
    """
    return validate_transactions(pd.read_csv(_resolve(path)), drop_invalid=drop_invalid)


def load_labels(path):
    """Read and validate a labels CSV (plain or gzipped).

    :param path: path to train_v2.csv (or .csv.gz)
    :return: clean labels dataframe
    """
    return validate_labels(pd.read_csv(_resolve(path)))
