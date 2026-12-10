"""Metrics, bootstrap confidence intervals, and a retention-campaign value analysis."""
import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)

# Assumptions for the retention-offer analysis. They are illustrative only; see README.
CAMPAIGN = {
    "value_of_saved_user_ntd": 894,  # 6 months of the standard 149 NTD/month plan
    "offer_cost_ntd": 50,            # e.g. a discount coupon or promo
    "offer_success_rate": 0.30,      # share of would-be churners who stay because of the offer (assumed)
}


def top_k_stats(y, p, frac):
    """Precision, recall and lift when targeting the top `frac` of users by score.

    :param y: 0/1 true labels
    :param p: predicted churn scores
    :param frac: fraction of users targeted, e.g. 0.1
    :return: dict with precision, recall, lift
    """
    y = np.asarray(y)
    k = max(1, int(round(frac * len(y))))
    idx = np.argsort(-np.asarray(p), kind="stable")[:k]
    prec = y[idx].mean()
    return {"precision": float(prec), "recall": float(y[idx].sum() / max(1, y.sum())),
            "lift": float(prec / y.mean())}


def classification_metrics(y, p, threshold=0.5):
    """Full set of metrics for one model on one dataset.

    :param y: 0/1 true labels
    :param p: predicted churn probabilities
    :param threshold: cut-off for turning probabilities into 0/1 decisions
    :return: dict of metric name -> value
    """
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out = {
        "log_loss": log_loss(y, p), "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
        "accuracy": float((yhat == y).mean()),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "threshold": float(threshold), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    for frac in (0.05, 0.10, 0.20):
        for k, v in top_k_stats(y, p, frac).items():
            out[f"{k}_top{int(frac * 100)}pct"] = v
    return {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in out.items()}


def campaign_profit(y, targeted, campaign=CAMPAIGN):
    """Expected net value (NTD) of sending the offer to the targeted users.

    :param y: 0/1 true labels
    :param targeted: boolean array, True = user receives the offer
    :param campaign: dict of campaign assumptions
    :return: expected profit in NTD
    """
    y = np.asarray(y)
    t = np.asarray(targeted, dtype=bool)
    gain = y[t].sum() * campaign["offer_success_rate"] * campaign["value_of_saved_user_ntd"]
    return float(gain - t.sum() * campaign["offer_cost_ntd"])


def profit_curve(y, p, campaign=CAMPAIGN, n_points=101):
    """Expected profit when targeting the top x% of users ranked by `p`.

    :param y: 0/1 true labels
    :param p: predicted scores
    :param campaign: dict of campaign assumptions
    :param n_points: number of points between 0% and 100%
    :return: tuple (fractions array, profits array)
    """
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="stable")
    cum_churn = np.concatenate([[0], np.cumsum(y[order])])
    fracs = np.linspace(0, 1, n_points)
    ks = np.round(fracs * len(y)).astype(int)
    gain = cum_churn[ks] * campaign["offer_success_rate"] * campaign["value_of_saved_user_ntd"]
    return fracs, gain - ks * campaign["offer_cost_ntd"]


def bootstrap_ci(y, preds, metric, n_boot=500, seed=0):
    """Bootstrap 95% CIs for a metric for each model, and for differences vs the first model.

    The same resampled rows are used for every model (paired bootstrap).

    :param y: 0/1 true labels
    :param preds: dict model name -> predicted probabilities; the first entry is the reference
    :param metric: function (y, p) -> float
    :param n_boot: number of bootstrap resamples
    :param seed: random seed
    :return: dict name -> {"lo", "hi"}, plus "diff_<name>" -> {"mean", "lo", "hi"}
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    names = list(preds)
    vals = {n: [] for n in names}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for name in names:
            vals[name].append(metric(y[idx], np.asarray(preds[name])[idx]))
    out = {name: {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
           for name, v in vals.items()}
    ref = np.array(vals[names[0]])
    for name in names[1:]:
        d = np.array(vals[name]) - ref
        out[f"diff_{name}_minus_{names[0]}"] = {"mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)),
                                                 "hi": float(np.percentile(d, 97.5))}
    return out
