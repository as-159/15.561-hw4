"""End-to-end pipeline: reproduces every number and figure on the project webpage.

Usage (from the repository root):
    python scripts/run_pipeline.py              # full run, ~2-4 minutes on a laptop
    python scripts/run_pipeline.py --quick      # smaller grid and bootstrap, for a smoke test

Outputs:
    results/metrics.json          all numbers shown on the webpage
    results/test_predictions.csv  held-out test users with labels and each model's score
    results/model.joblib          the selected gradient-boosting model
    docs/figures/*.png            all figures on the webpage
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (average_precision_score, log_loss, precision_recall_curve,  # noqa: E402
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from churn.data import load_labels, load_transactions  # noqa: E402
from churn.evaluate import (CAMPAIGN, bootstrap_ci, campaign_profit,  # noqa: E402
                            classification_metrics, profit_curve)
from churn.features import CUTOFF, FEATURES, LEAKY_CUTOFF, build_features, make_dataset  # noqa: E402
from churn.models import RuleBaseline, make_gbm, make_logistic  # noqa: E402

SEED = 42
# Colors: reference categorical palette slots 1-3 plus a neutral for the random baseline.
C = {"gbm": "#2a78d6", "logreg": "#eb6834", "rule": "#1baf7a", "random": "#8a8984", "leaky": "#e34948"}
NAMES = {"rule": "Rule baseline (non-AI)", "logreg": "Logistic regression", "gbm": "Gradient boosting"}


def style():
    """Set a quiet, consistent matplotlib style for all figures.

    :return: None
    """
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def parse_args():
    """Read command-line options.

    :return: argparse.Namespace
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"), help="folder with transactions_v2.csv[.gz] and train_v2.csv[.gz]")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--fig-dir", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--quick", action="store_true", help="small grid and bootstrap for a fast smoke test")
    return ap.parse_args()


def main():
    """Run the full pipeline and write metrics, predictions, model and figures.

    :return: None
    """
    args = parse_args()
    out, figs = Path(args.out_dir), Path(args.fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    style()
    t0 = time.time()
    M = {"seed": SEED, "cutoff": str(CUTOFF.date()), "campaign_assumptions": CAMPAIGN}

    # ---------- 1. Load and validate ----------
    tx, dq = load_transactions(Path(args.data_dir) / "transactions_v2.csv")
    labels = load_labels(Path(args.data_dir) / "train_v2.csv")
    M["data_quality"] = dq
    print(f"[load] {dq}  labels={len(labels):,}  ({time.time() - t0:.0f}s)")

    # Why the cutoff matters: how many transactions fall in the label month?
    in_label_month = (tx["transaction_date"] > CUTOFF).mean()
    lab_users = set(labels["msno"])
    users_pre = set(tx.loc[tx["transaction_date"] <= CUTOFF, "msno"])
    M["data_profile"] = {
        "labelled_users": len(labels),
        "label_churn_rate_all": float(labels["is_churn"].mean()),
        "share_tx_in_label_month": float(in_label_month),
        "labelled_users_with_history_before_cutoff": len(lab_users & users_pre),
    }

    # ---------- 2. Honest dataset: features as of 2017-02-28 ----------
    X, y = make_dataset(tx, labels, CUTOFF)
    M["data_profile"]["model_population"] = int(len(y))
    M["data_profile"]["model_population_churn_rate"] = float(y.mean())
    # Label-alignment check: under the official labeller, March-cohort users should have a
    # membership that expires in March 2017 as of the cutoff. Report how often that holds here.
    exp_month = (CUTOFF + pd.to_timedelta(X["days_to_expire"], unit="D")).dt.to_period("M").astype(str)
    M["data_profile"]["expiry_month_as_of_cutoff"] = exp_month.value_counts(normalize=True).head(5).round(4).to_dict()
    M["data_profile"]["share_last_payment_in_feb"] = float((X["days_since_last_tx"] <= 28).mean())
    print(f"[features] n={len(y):,} churn rate={y.mean():.3f}")

    # 60 / 20 / 20 stratified split. The test set is used once, at the end.
    idx_tr, idx_tmp = train_test_split(X.index, test_size=0.4, stratify=y, random_state=SEED)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.5, stratify=y.loc[idx_tmp], random_state=SEED)
    Xtr, ytr, Xva, yva, Xte, yte = X.loc[idx_tr], y.loc[idx_tr], X.loc[idx_va], y.loc[idx_va], X.loc[idx_te], y.loc[idx_te]
    M["split"] = {"train": len(idx_tr), "validation": len(idx_va), "test": len(idx_te),
                  "train_churn": float(ytr.mean()), "val_churn": float(yva.mean()), "test_churn": float(yte.mean())}

    # ---------- 3. Fit candidates; choose GBM settings on validation log loss ----------
    rule = RuleBaseline().fit(Xtr, ytr)
    logreg = make_logistic().fit(Xtr, ytr)

    grid = [dict(learning_rate=lr, max_leaf_nodes=nl, l2_regularization=l2)
            for lr in (0.05, 0.1) for nl in (15, 31, 63) for l2 in (0.0, 1.0)]
    if args.quick:
        grid = grid[:2]
    tuning = []
    for params in grid:
        m = make_gbm(**params, seed=SEED).fit(Xtr, ytr)
        ll = log_loss(yva, m.predict_proba(Xva)[:, 1])
        tuning.append({**params, "val_log_loss": ll, "n_trees": int(m.n_iter_)})
        print(f"[tune] {params} val_logloss={ll:.4f} trees={m.n_iter_}")
    best = min(tuning, key=lambda r: r["val_log_loss"])
    best_params = {k: best[k] for k in ("learning_rate", "max_leaf_nodes", "l2_regularization")}
    gbm = make_gbm(**best_params, seed=SEED).fit(Xtr, ytr)
    M["tuning"] = tuning
    M["gbm_best_params"] = {**best_params, "n_trees": int(gbm.n_iter_)}

    models = {"rule": rule, "logreg": logreg, "gbm": gbm}
    M["validation"] = {k: classification_metrics(yva, m.predict_proba(Xva)[:, 1]) for k, m in models.items()}

    # Decision threshold from the campaign economics, not from the test set:
    # make the offer when p * success_rate * value > cost.
    thr = CAMPAIGN["offer_cost_ntd"] / (CAMPAIGN["offer_success_rate"] * CAMPAIGN["value_of_saved_user_ntd"])
    M["decision_threshold"] = thr

    # ---------- 4. Final evaluation on the untouched test set ----------
    P = {k: m.predict_proba(Xte)[:, 1] for k, m in models.items()}
    test = {}
    for k, p in P.items():
        test[k] = classification_metrics(yte, p, threshold=thr)
        if k == "rule":  # the rule makes 0/1 decisions; score it on its own flags
            flags = RuleBaseline.flag(Xte)
            yv = yte.to_numpy()
            tp, fp_, fn_ = int(((flags == 1) & (yv == 1)).sum()), int(((flags == 1) & (yv == 0)).sum()), int(((flags == 0) & (yv == 1)).sum())
            test[k].update({"precision_flag": tp / max(1, tp + fp_), "recall_flag": tp / max(1, tp + fn_),
                            "f1_flag": 2 * tp / max(1, 2 * tp + fp_ + fn_), "accuracy_flag": float((flags == yv).mean()),
                            "tp_flag": tp, "fp_flag": fp_, "fn_flag": fn_, "tn_flag": int(len(yv) - tp - fp_ - fn_),
                            "share_flagged": float(flags.mean())})
    base = np.full(len(yte), ytr.mean())
    test["prior_only"] = {"log_loss": float(log_loss(yte, base)), "roc_auc": 0.5, "pr_auc": float(yte.mean()),
                          "accuracy_always_stay": float(1 - yte.mean())}
    M["test"] = test

    # Paired bootstrap CIs (rule is the reference).
    nb = 100 if args.quick else 500
    M["bootstrap"] = {
        "roc_auc": bootstrap_ci(yte, P, roc_auc_score, n_boot=nb),
        "pr_auc": bootstrap_ci(yte, P, average_precision_score, n_boot=nb),
        "log_loss": bootstrap_ci(yte, P, lambda a, b: log_loss(a, np.clip(b, 1e-6, 1 - 1e-6), labels=[0, 1]), n_boot=nb),
    }

    # Campaign value on test: model at the cost-based threshold vs rule vs contact everyone.
    M["campaign_test"] = {
        "gbm_threshold": campaign_profit(yte, P["gbm"] >= thr),
        "logreg_threshold": campaign_profit(yte, P["logreg"] >= thr),
        "rule_flags": campaign_profit(yte, RuleBaseline.flag(Xte) == 1),
        "everyone": campaign_profit(yte, np.ones(len(yte), bool)),
        "nobody": 0.0,
        "n_test": int(len(yte)),
        "gbm_n_targeted": int((P["gbm"] >= thr).sum()),
        "rule_n_targeted": int(RuleBaseline.flag(Xte).sum()),
    }

    # ---------- 5. Where does it fail? Subgroups on test ----------
    def seg(mask, name):
        yy = yte[mask]
        row = {"segment": name, "n": int(mask.sum()), "churn_rate": float(yy.mean())}
        for k in ("rule", "logreg", "gbm"):
            row[f"{k}_auc"] = float(roc_auc_score(yy, P[k][mask])) if yy.nunique() == 2 else None
            row[f"{k}_pr_auc"] = float(average_precision_score(yy, P[k][mask])) if yy.nunique() == 2 else None
        return row

    ar = Xte["last_auto_renew"].to_numpy() == 1
    dsl = Xte["days_since_last_tx"].to_numpy()
    ten = Xte["tenure_days"].to_numpy()
    segments = [
        seg(ar, "Auto-renew ON"), seg(~ar, "Auto-renew OFF"),
        seg(dsl <= 28, "Last payment in Feb 2017"), seg(dsl > 28, "Last payment before Feb 2017"),
        seg(ten <= 30, "Tenure in data <= 30 days"), seg(ten > 30, "Tenure in data > 30 days"),
    ]
    M["segments"] = segments

    # Error analysis: most confident mistakes by the GBM at the decision threshold.
    te_df = Xte.copy()
    te_df["is_churn"] = yte
    for k, p in P.items():
        te_df[f"p_{k}"] = p
    fn = te_df[(te_df.is_churn == 1) & (te_df.p_gbm < thr)]
    fp = te_df[(te_df.is_churn == 0) & (te_df.p_gbm >= thr)]
    M["errors"] = {
        "false_negatives": int(len(fn)), "false_positives": int(len(fp)),
        "fn_share_auto_renew_on": float(fn.last_auto_renew.mean()) if len(fn) else None,
        "fn_median_days_to_expire": float(fn.days_to_expire.median()) if len(fn) else None,
        "fp_share_auto_renew_off": float((fp.last_auto_renew == 0).mean()) if len(fp) else None,
    }
    te_df.reset_index().rename(columns={"index": "msno"}).to_csv(out / "test_predictions.csv", index=False)

    # ---------- 6. Feature importance (on validation, so test stays clean) ----------
    sub = Xva.sample(min(8000, len(Xva)), random_state=SEED)
    pi = permutation_importance(gbm, sub, yva.loc[sub.index], scoring="neg_log_loss",
                                n_repeats=3 if args.quick else 5, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
    M["permutation_importance_val_logloss"] = imp.round(5).to_dict()

    # ---------- 7. Leakage demonstration ----------
    # Same users, same split, but features include March 2017, the month the label is based on.
    Xleak = build_features(tx, LEAKY_CUTOFF).reindex(X.index)
    leaky = make_gbm(**best_params, seed=SEED).fit(Xleak.loc[idx_tr], ytr)
    p_leak = leaky.predict_proba(Xleak.loc[idx_te])[:, 1]
    M["leakage_demo"] = {
        "description": "Same model and users; features computed through 2017-03-31 (includes the label month).",
        "test": classification_metrics(yte, p_leak, threshold=thr),
    }
    leak_sub = Xleak.loc[sub.index]
    pi_leak = permutation_importance(leaky, leak_sub, yva.loc[sub.index],
                                     scoring="neg_log_loss", n_repeats=3, random_state=SEED)
    M["leakage_demo"]["top_features"] = (pd.Series(pi_leak.importances_mean, index=FEATURES)
                                         .sort_values(ascending=False).head(5).round(4).to_dict())
    print(f"[leak] leaky AUC={M['leakage_demo']['test']['roc_auc']:.4f} vs honest AUC={test['gbm']['roc_auc']:.4f}")

    # ---------- 8. Figures ----------
    make_figures(figs, yte, P, p_leak, imp, segments, M, thr)

    joblib.dump({"model": gbm, "features": FEATURES, "cutoff": str(CUTOFF.date()), "threshold": thr}, out / "model.joblib")
    M["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(M, indent=2, default=float))
    print(f"[done] wrote {out / 'metrics.json'} in {M['runtime_seconds']}s")
    for k in ("rule", "logreg", "gbm"):
        t = test[k]
        print(f"  {k:7s} logloss={t['log_loss']:.4f} auc={t['roc_auc']:.4f} pr_auc={t['pr_auc']:.4f}")


def make_figures(figs, yte, P, p_leak, imp, segments, M, thr):
    """Draw every figure used on the webpage.

    :param figs: output folder for PNG files
    :param yte: test labels
    :param P: dict model key -> test probabilities
    :param p_leak: test probabilities of the leaky model
    :param imp: permutation importance Series (GBM, validation)
    :param segments: list of subgroup metric dicts
    :param M: metrics dict (for annotations)
    :param thr: decision threshold
    :return: None
    """
    order = ["gbm", "logreg", "rule"]

    # ROC and precision-recall
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for k in order:
        fpr, tpr, _ = roc_curve(yte, P[k])
        ax[0].plot(fpr, tpr, color=C[k], label=f"{NAMES[k]} (AUC {M['test'][k]['roc_auc']:.3f})",
                   drawstyle="steps-post" if k == "rule" else "default")
        pr, rc, _ = precision_recall_curve(yte, P[k])
        ax[1].plot(rc, pr, color=C[k], label=f"{NAMES[k]} (AP {M['test'][k]['pr_auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], ls="--", lw=1, color=C["random"], label="Random")
    ax[1].axhline(yte.mean(), ls="--", lw=1, color=C["random"], label=f"Random ({yte.mean():.3f})")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    ax[1].set(xlabel="Recall (share of churners caught)", ylabel="Precision", title="Precision-recall (test set)")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "lower left", fontsize=8)
    fig.savefig(figs / "roc_pr.png")
    plt.close(fig)

    # Calibration
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=C["random"], label="Perfect calibration")
    for k in ("gbm", "logreg"):
        fp_, mp_ = calibration_curve(yte, P[k], n_bins=10, strategy="quantile")
        ax.plot(mp_, fp_, marker="o", ms=5, color=C[k], label=NAMES[k])
    ax.set(xlabel="Predicted churn probability", ylabel="Observed churn rate", title="Calibration (test set, deciles)")
    ax.legend(fontsize=8)
    fig.savefig(figs / "calibration.png")
    plt.close(fig)

    # Campaign profit curve
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k in ("gbm", "logreg"):
        f, pr = profit_curve(yte, P[k])
        ax.plot(f * 100, pr / 1000, color=C[k], label=NAMES[k])
    rf = M["campaign_test"]["rule_n_targeted"] / M["campaign_test"]["n_test"]
    ax.scatter([rf * 100], [M["campaign_test"]["rule_flags"] / 1000], s=60, color=C["rule"], zorder=5,
               edgecolor="white", linewidth=2, label=NAMES["rule"])
    f, pr = profit_curve(yte, np.random.default_rng(0).random(len(yte)))
    ax.plot(f * 100, pr / 1000, ls="--", lw=1, color=C["random"], label="Random targeting")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set(xlabel="Share of test users who get the retention offer (%)", ylabel="Expected net value (thousand NTD)",
           title="Retention campaign value on the test set (illustrative assumptions)")
    ax.legend(fontsize=8)
    fig.savefig(figs / "profit_curve.png")
    plt.close(fig)

    # Permutation importance
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(top.index, top.values, color=C["gbm"], height=0.6)
    ax.set(xlabel="Increase in validation log loss when feature is shuffled", title="What the model relies on")
    ax.grid(axis="y", visible=False)
    fig.savefig(figs / "importance.png")
    plt.close(fig)

    # Leakage comparison
    vals = [M["test"]["rule"]["roc_auc"], M["test"]["gbm"]["roc_auc"], M["leakage_demo"]["test"]["roc_auc"]]
    labels = ["Rule baseline\n(as of Feb 28)", "Gradient boosting\n(as of Feb 28)", "Gradient boosting\nwith March data (leaky)"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(labels, vals, color=[C["rule"], C["gbm"], C["leaky"]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set(ylim=(0.5, 1.05), ylabel="Test ROC AUC", title="Using data from the label month inflates performance")
    ax.grid(axis="x", visible=False)
    fig.savefig(figs / "leakage.png")
    plt.close(fig)

    # Subgroups
    seg = pd.DataFrame(segments)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(seg))
    w = 0.26
    for i, k in enumerate(order):
        ax.bar(x + (i - 1) * w, seg[f"{k}_auc"].fillna(0.5), width=w - 0.02, color=C[k], label=NAMES[k])
    ax.axhline(0.5, ls="--", lw=1, color=C["random"])
    ax.set_xticks(x, [f"{s.replace(' 2017', '').replace('Tenure in data', 'Tenure')}\nn={n:,}\nchurn {c:.0%}"
                      for s, n, c in zip(seg.segment, seg.n, seg.churn_rate)], fontsize=8)
    ax.set(ylim=(0.25, 1.0), ylabel="ROC AUC within segment", title="Ranking quality by segment (test set)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.savefig(figs / "segments.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
