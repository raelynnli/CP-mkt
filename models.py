"""
models.py
=========
Thin wrappers around scikit-learn's HistGradientBoosting estimators for
the two prediction tasks:

  MarketingClassifier  – churn prediction (binary classification)
  MarketingRegressor   – CLV / log-spend  (continuous regression)

Both expose a consistent interface:
  .fit(X_train, y_train)
  .predict(X)              → point predictions
  .predict_proba(X)        → [P(y=0|x), P(y=1|x)]  (classifier only)
  .predict_std(X)          → heteroskedastic std estimate (regressor only)

HistGradientBoostingRegressor/Classifier are chosen for speed and native
missing-value support. If XGBoost is installed, swap by simply replacing
HistGradientBoostingClassifier → XGBClassifier in fit().

The regressor also fits a secondary model on squared residuals to estimate
per-sample prediction uncertainty, enabling the locally-adaptive
nonconformity score  s(x,y) = |y − ŷ(x)| / σ̂(x).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    GradientBoostingRegressor,
)


# ── Classification ─────────────────────────────────────────────────────────────

class MarketingClassifier(BaseEstimator):
    """
    Gradient-boosted churn classifier.

    Parameters
    ----------
    n_estimators : int   – number of boosting rounds
    max_depth    : int   – max tree depth (None = unlimited)
    learning_rate: float
    seed         : int
    """

    def __init__(
        self,
        n_estimators:  int   = 200,
        max_depth:     int   = 4,
        learning_rate: float = 0.05,
        seed:          int   = 42,
    ):
        self.n_estimators  = n_estimators
        self.max_depth     = max_depth
        self.learning_rate = learning_rate
        self.seed          = seed
        self._model        = None

    def fit(self, X, y) -> "MarketingClassifier":
        Xa, ya = np.array(X, dtype=float), np.array(y, dtype=int)
        self._model = HistGradientBoostingClassifier(
            max_iter=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            class_weight="balanced",
            random_state=self.seed,
        )
        self._model.fit(Xa, ya)
        return self

    def predict(self, X) -> np.ndarray:
        return self._model.predict(np.array(X, dtype=float))

    def predict_proba(self, X) -> np.ndarray:
        """Return (n, 2) array of class probabilities."""
        return self._model.predict_proba(np.array(X, dtype=float))

    def feature_importances(self, feature_names: list[str]) -> pd.Series:
        try:
            imp = self._model.feature_importances_
        except AttributeError:
            imp = np.ones(len(feature_names)) / len(feature_names)
        return pd.Series(imp, index=feature_names,
                         name="importance").sort_values(ascending=False)


# ── Regression ────────────────────────────────────────────────────────────────

class MarketingRegressor(BaseEstimator):
    """
    Gradient-boosted CLV regressor with heteroskedastic variance estimation.

    A secondary GradientBoostingRegressor is trained on log(squared residuals)
    from the primary model to produce per-sample uncertainty estimates σ̂(x).

    Parameters
    ----------
    n_estimators : int
    max_depth    : int
    learning_rate: float
    seed         : int
    """

    def __init__(
        self,
        n_estimators:  int   = 200,
        max_depth:     int   = 4,
        learning_rate: float = 0.05,
        seed:          int   = 42,
    ):
        self.n_estimators  = n_estimators
        self.max_depth     = max_depth
        self.learning_rate = learning_rate
        self.seed          = seed
        self._model        = None
        self._var_model    = None

    def fit(self, X, y) -> "MarketingRegressor":
        Xa, ya = np.array(X, dtype=float), np.array(y, dtype=float)

        self._model = HistGradientBoostingRegressor(
            max_iter=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.seed,
        )
        self._model.fit(Xa, ya)

        # Variance model on log(squared residuals) for adaptive intervals
        residuals  = ya - self._model.predict(Xa)
        log_sq_res = np.log(residuals ** 2 + 1e-6)
        self._var_model = GradientBoostingRegressor(
            n_estimators=100, max_depth=3,
            learning_rate=0.05, random_state=self.seed,
        )
        self._var_model.fit(Xa, log_sq_res)
        return self

    def predict(self, X) -> np.ndarray:
        return self._model.predict(np.array(X, dtype=float))

    def predict_std(self, X) -> np.ndarray:
        """Return per-sample estimated residual standard deviation σ̂(x)."""
        log_var = self._var_model.predict(np.array(X, dtype=float))
        return np.sqrt(np.exp(log_var)) + 1e-6

    def feature_importances(self, feature_names: list[str]) -> pd.Series:
        try:
            imp = self._model.feature_importances_
        except AttributeError:
            imp = np.ones(len(feature_names)) / len(feature_names)
        return pd.Series(imp, index=feature_names,
                         name="importance").sort_values(ascending=False)
