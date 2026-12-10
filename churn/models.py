"""Candidate approaches: a non-AI business rule, logistic regression, and gradient boosting."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


RECENCY_DAYS = 31


class RuleBaseline:
    """Non-AI rule a retention team could write by hand.

    Flag a subscriber as at risk if their latest transaction turned auto-renew
    off, was a cancellation, or if they have not paid in more than one monthly
    billing cycle (RECENCY_DAYS). The thresholds are business logic chosen
    in advance, not fitted. To get probabilities (for log loss), each of the
    two groups gets its churn rate from the training data.
    """

    def fit(self, X, y):
        """Learn the churn rate inside and outside the flagged group.

        :param X: feature dataframe (needs last_auto_renew, last_is_cancel, days_since_last_tx)
        :param y: 0/1 churn labels
        :return: self
        """
        flag = self.flag(X)
        prior = float(np.mean(y))
        self.rate_ = {k: float(np.mean(y[flag == k])) if (flag == k).any() else prior for k in (0, 1)}
        return self

    @staticmethod
    def flag(X):
        """Apply the hand-written rule.

        :param X: feature dataframe
        :return: numpy array of 0/1 flags (1 = predicted churn)
        """
        flag = ((X["last_auto_renew"] == 0) | (X["last_is_cancel"] == 1)
                | (X["days_since_last_tx"] > RECENCY_DAYS))
        return flag.astype(int).to_numpy()

    def predict_proba(self, X):
        """Return [P(stay), P(churn)] for each row, using the group churn rates.

        :param X: feature dataframe
        :return: array of shape (n, 2)
        """
        p = np.where(self.flag(X) == 1, self.rate_[1], self.rate_[0])
        return np.column_stack([1 - p, p])


def make_logistic():
    """Logistic regression with scaled numeric and one-hot categorical inputs.

    :return: unfitted sklearn Pipeline
    """
    pre = ColumnTransformer([
        ("num", Pipeline([("log", _SignedLog()), ("sc", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000, C=1.0))])


def make_gbm(learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.0, min_samples_leaf=40, seed=42):
    """Histogram gradient-boosted trees (sklearn's LightGBM-style learner).

    Uses early stopping on an internal 10% split to choose the number of trees.

    :param learning_rate: shrinkage per boosting step
    :param max_leaf_nodes: maximum leaves per tree (model complexity)
    :param l2_regularization: L2 penalty on leaf values
    :param min_samples_leaf: minimum training rows per leaf
    :param seed: random seed
    :return: unfitted HistGradientBoostingClassifier
    """
    cat_mask = [c in CATEGORICAL_FEATURES for c in FEATURES]
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2_regularization, min_samples_leaf=min_samples_leaf,
        max_iter=1000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
        categorical_features=cat_mask, random_state=seed,
    )


class _SignedLog:
    """sign(x) * log1p(|x|) so heavy-tailed counts and amounts suit a linear model."""

    def fit(self, X, y=None):
        """No-op fit (stateless transform).

        :param X: input array
        :param y: ignored
        :return: self
        """
        return self

    def transform(self, X):
        """Apply the signed log transform.

        :param X: numeric array or dataframe
        :return: numpy array, same shape, missing values filled with 0
        """
        X = np.asarray(pd.DataFrame(X).fillna(0), dtype=float)
        return np.sign(X) * np.log1p(np.abs(X))

    def get_params(self, deep=True):
        """Return no parameters (needed for sklearn cloning).

        :param deep: ignored
        :return: empty dict
        """
        return {}

    def set_params(self, **params):
        """Accept no parameters (needed for sklearn cloning).

        :param params: ignored
        :return: self
        """
        return self
