# Predicting Subscriber Churn (15.561 HW4)

Predict which KKBox music-streaming subscribers will **churn**, meaning they do not renew within 30 days after their subscription expires. The scores are used to decide who gets a retention offer. Gradient-boosted trees are compared with logistic regression and with a hand-written (non-AI) CRM rule, all on a held-out test set.

**Webpage:** <https://as-159.github.io/15.561-hw4/>, served by GitHub Pages from `docs/`. It has a home overview plus three pages: **Problem & why AI/ML** (sections 1–2), **Data, models & evaluation** (3–5) and **Results & limitations** (6–10).

| Test set (n = 18,538) | Log loss ↓ | ROC AUC ↑ | PR AUC ↑ |
|---|---|---|---|
| Rule baseline (non-AI) | 0.409 | 0.674 | 0.336 |
| Logistic regression | 0.201 | 0.928 | 0.858 |
| **Gradient boosting** | **0.154** | **0.940** | **0.905** |
| *Leaky model that uses March data (invalid)* | *0.029* | *0.999* | *0.995* |

## Repository layout

```
churn/                 Python package
  data.py              load + validate CSVs (schema, dates, ranges, duplicates)
  features.py          per-user features as of a cutoff date (leakage guard)
  models.py            rule baseline, logistic regression, gradient boosting
  evaluate.py          metrics, bootstrap CIs, retention-campaign value
scripts/
  run_pipeline.py      end-to-end run -> results/ and docs/figures/
  build_site.py        builds the website (docs/*.html) from results/metrics.json
  predict.py           scores a new transactions file with the saved model
tests/test_pipeline.py unit tests (validation, leakage guard, features, metrics)
data/                  input data, gzipped (see "Data")
results/               metrics.json, test_predictions.csv, model.joblib
docs/                  website: index.html (overview), problem.html, approach.html, results.html + figures/
WSDMChurnLabeller.scala  official churn-label definition from the competition (reference only)
```

## Data

| File | Source | Used for |
|---|---|---|
| `data/transactions_v2.csv.gz` | [Kaggle: WSDM KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data), also on [Mendeley Data, doi:10.17632/mv3f8bdrvy.1](https://data.mendeley.com/datasets/mv3f8bdrvy/1) (CC BY 4.0) | features |
| `data/train_v2.csv.gz` | Same Kaggle competition | churn labels (users expiring in March 2017) |

The files are committed gzip-compressed so the project runs right after cloning. The code reads `.csv` or `.csv.gz`. To use fresh copies, download `transactions_v2.csv` and `train_v2.csv` from Kaggle (you need to accept the competition rules) and put them in `data/`.

**Leakage note:** about 75% of the transactions happen in March 2017. That is the same month whose renewals define the labels. All features are therefore built only from transactions on or before **2017-02-28**. This leaves 92,686 labelled users with prior history.

## How to reproduce every number and figure on the webpage

Tested with Python 3.9 on macOS. No GPU or API keys needed.

1. Clone the repository and go into it:

```bash
git clone https://github.com/as-159/15.561-hw4.git
```

```bash
cd 15.561-hw4
```

2. Create an environment and install the pinned dependencies:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

3. Run the unit tests (about 2 seconds):

```bash
python -m pytest -q
```

4. Run the full pipeline (about 90 seconds). It writes `results/metrics.json`, `results/test_predictions.csv`, `results/model.joblib` and the six figures in `docs/figures/`:

```bash
python scripts/run_pipeline.py
```

5. Rebuild the webpage from the new metrics:

```bash
python scripts/build_site.py
```

Open `docs/index.html` in a browser and use the side menu to move between pages. Every number on the site is read from `results/metrics.json`.

Everything is seeded (`SEED = 42`), so a rerun gives the same split, model and metrics. Last digits may differ slightly across scikit-learn versions. `python scripts/run_pipeline.py --quick` runs a smaller tuning grid and bootstrap as a smoke test (about 45 seconds).

### Where each webpage item comes from

| Webpage item | Produced by | Stored in |
|---|---|---|
| Results table, KPIs, confidence intervals | `run_pipeline.py` step 4 | `results/metrics.json` → `test`, `bootstrap` |
| ROC / PR curves | `make_figures` | `docs/figures/roc_pr.png` |
| Calibration | `make_figures` | `docs/figures/calibration.png` |
| Campaign value | `campaign_test`, `profit_curve` | `docs/figures/profit_curve.png` |
| Feature importance | step 6 (validation set) | `docs/figures/importance.png` |
| Segment / failure analysis | step 5 | `docs/figures/segments.png`, `metrics.json` → `segments`, `errors` |
| Leakage demonstration | step 7 | `docs/figures/leakage.png`, `metrics.json` → `leakage_demo` |

## Method in brief

- **Population and cutoff:** labelled March-2017 users with at least one transaction on or before 2017-02-28. Features use only that history (`churn/features.py`).
- **Split:** stratified 60/20/20 train/validation/test. Model settings were tuned on validation log loss over a 12-point grid. The test set is scored once.
- **Models:**
  - Non-AI rule: auto-renew off, or cancelled, or no payment in more than 31 days. Each flagged and unflagged group is given its training churn rate, so the rule also produces probabilities.
  - Logistic regression: log-transformed, standardized numeric features plus one-hot payment method.
  - `HistGradientBoostingClassifier`: early stopping, native categorical payment method.
- **Metrics:** log loss (the competition metric), ROC AUC, PR AUC, Brier score, calibration, precision/recall at a cost-based threshold, precision/lift in the top 5/10/20%, and paired-bootstrap 95% CIs.
- **Decision threshold:** send the offer when P(churn) × success rate × value > cost, i.e. P > 0.186 under the illustrative assumptions in `churn/evaluate.py` (`CAMPAIGN`). Change those values to fit your own costs.

## Scoring new data and error handling

```bash
python scripts/predict.py --transactions data/transactions_v2.csv.gz --as-of 2017-02-28 --out scores.csv
```

Input checks (`churn/data.py`):

- missing columns → error
- empty file → error
- unparseable dates, negative amounts, non-0/1 flags, missing IDs → rows dropped and counted (or an error with `drop_invalid=False`)
- duplicate rows → removed
- duplicate or non-binary labels → error

`build_features` ignores every transaction after the as-of date, and stops with an error if there is no history. `predict.py` reports these problems as a one-line message and exits with code 1.

The model was trained on users whose subscriptions were about to expire. Scores for other users, such as long-dormant accounts, are outside what it was trained on.

## Limitations

See the [Limitations](https://as-159.github.io/15.561-hw4/results.html#limitations) section of the site:

- The model predicts who is likely to leave, not who an offer would change. That needs an uplift model or an A/B test.
- Only part of each user's transaction history is available.
- The labels and the transaction file do not line up perfectly.
- There is only one labelled month, so the model could not be tested on a later month.
- There are no demographic fields, so fairness could not be checked.

## AI assistance

The code was developed with Claude Code (an AI coding agent) under the author's direction. The reflection report on that process is submitted separately.
