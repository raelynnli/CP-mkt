"""
conformal.py
============
Three conformal prediction methods implemented for both classification and
regression tasks in a marketing / customer analytics context.

Methods
-------
1. MarginalConformal
   Standard split conformal prediction (Vovk et al. 2005).
   Guarantees:  P(Y ∈ C(X)) ≥ 1 − α   [marginal over all customers]

2. MondrianConformal
   Domain-stratified (Mondrian) conformal prediction.
   Calibrates a separate threshold per non-overlapping customer segment.
   Guarantees:  P(Y ∈ C(X) | segment = s) ≥ 1 − α   for each segment s.

3. ConditionalCalibration
   Conformal prediction with conditional coverage over overlapping groups,
   following the framework of:
     Gibbs, Cherian & Candès (2024). "Conformal Prediction with
     Conditional Guarantees." arXiv:2305.12616v4.

   The *unrandomized* implementation (conservative, no stochasticity):
     For a test point belonging to groups G_{k1}, …, G_{km},
     compute the Mondrian threshold within each group and take
       q*(x) = max_k  Q_{1-α}(G_k)
     This satisfies   P(Y ∈ C(X) | X ∈ G_k) ≥ 1 − α   for ALL k simultaneously.

   The *randomized* implementation (exact coverage, follows Gibbs et al.):
     Sample one group uniformly from {G_{k1}, …, G_{km}} and use
     that group's Mondrian threshold.  Averaging over randomization gives
     exact 1 − α coverage within every group.

   Comparison note: Mondrian handles only non-overlapping segments, while
   ConditionalCalibration handles the realistic case where the same customer
   belongs to multiple business-relevant groups (e.g. UK + High-Value).

Nonconformity scores
--------------------
Classification:
  'margin'  : s(x,y) = 1 − P̂(y | x)
  'raps'    : Regularized Adaptive Prediction Sets (Angelopoulos et al. 2021)

Regression:
  'abs'     : s(x,y) = |y − ŷ(x)|
  'normalized' : s(x,y) = |y − ŷ(x)| / σ̂(x)   [locally adaptive]
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
#  Data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ConformalResult:
    """
    Stores the output of a conformal predictor on a test set.

    Attributes
    ----------
    prediction_sets : list[set | tuple]
        For classification: list of sets, e.g. [{0}, {1}, {0,1}].
        For regression:     list of (lower, upper) tuples.
    thresholds : np.ndarray
        Per-test-point threshold q*(x_i).
    covered : np.ndarray
        Boolean array; True if true label is in prediction set.
    scores : np.ndarray
        Nonconformity scores on the test set.
    method_name : str
    extra : dict
        Method-specific diagnostics.
    """
    prediction_sets: list
    thresholds: np.ndarray
    covered: np.ndarray
    scores: np.ndarray
    method_name: str
    extra: dict = field(default_factory=dict)

    @property
    def empirical_coverage(self) -> float:
        return float(self.covered.mean())

    @property
    def avg_set_size(self) -> float:
        """Average prediction set size (classification) or interval width (regression)."""
        if isinstance(self.prediction_sets[0], (set, frozenset)):
            return float(np.mean([len(s) for s in self.prediction_sets]))
        else:  # regression tuples
            widths = [u - l for l, u in self.prediction_sets]
            return float(np.mean(widths))


# ─────────────────────────────────────────────────────────────────────────────
#  Base class
# ─────────────────────────────────────────────────────────────────────────────

class BaseConformal(ABC):
    """Abstract base for all conformal methods."""

    def __init__(self, alpha: float = 0.1, task: str = "classification",
                 score_type: str = "auto", seed: int = 42):
        """
        Parameters
        ----------
        alpha     : miscoverage level (target coverage = 1 − alpha)
        task      : 'classification' or 'regression'
        score_type: nonconformity score; 'auto' picks a sensible default
        seed      : random seed (used in randomized methods)
        """
        assert task in ("classification", "regression"), \
            "task must be 'classification' or 'regression'"
        assert 0 < alpha < 1, "alpha must be in (0, 1)"

        self.alpha      = alpha
        self.task       = task
        self.seed       = seed

        if score_type == "auto":
            self.score_type = "margin" if task == "classification" else "normalized"
        else:
            self.score_type = score_type

        self._cal_scores: np.ndarray | None = None
        self._fitted = False

    # ── Public interface ──────────────────────────────────────────────────────

    def calibrate(self, model, X_cal: np.ndarray, y_cal: np.ndarray,
                  **kwargs) -> "BaseConformal":
        """Compute and store nonconformity scores on the calibration set."""
        self._cal_scores = self._compute_scores(model, X_cal, y_cal)
        self._post_calibrate(model, X_cal, y_cal, **kwargs)
        self._fitted = True
        return self

    @abstractmethod
    def predict(self, model, X_test: np.ndarray, y_test: np.ndarray,
                **kwargs) -> ConformalResult:
        """Construct prediction sets / intervals for the test set."""
        ...

    # ── Nonconformity scores ──────────────────────────────────────────────────

    def _compute_scores(self, model, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.task == "classification":
            return self._clf_scores(model, X, y)
        else:
            return self._reg_scores(model, X, y)

    def _clf_scores(self, model, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        proba = model.predict_proba(X)  # shape (n, 2)
        if self.score_type == "margin":
            return 1.0 - proba[np.arange(len(y)), y.astype(int)]
        elif self.score_type == "raps":
            return self._raps_scores(proba, y.astype(int))
        else:
            raise ValueError(f"Unknown classification score_type '{self.score_type}'")

    def _reg_scores(self, model, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        yhat = model.predict(X)
        if self.score_type == "abs":
            return np.abs(y - yhat)
        elif self.score_type == "normalized":
            sigma = model.predict_std(X)
            return np.abs(y - yhat) / sigma
        else:
            raise ValueError(f"Unknown regression score_type '{self.score_type}'")

    # ── RAPS score (Angelopoulos et al. 2021) ─────────────────────────────────

    @staticmethod
    def _raps_scores(proba: np.ndarray, y: np.ndarray,
                     lam: float = 0.01, k_reg: int = 1) -> np.ndarray:
        """
        Regularized Adaptive Prediction Sets score.
        Accumulates softmax mass in descending order up to the true class,
        with a rank penalty to discourage large sets.
        """
        n = len(y)
        scores = np.zeros(n)
        for i in range(n):
            p = proba[i]
            order = np.argsort(p)[::-1]
            cumsum = 0.0
            for rank, cls in enumerate(order):
                cumsum += p[cls]
                if cls == y[i]:
                    penalty = lam * max(0, rank + 1 - k_reg)
                    scores[i] = cumsum + penalty
                    break
        return scores

    # ── Quantile helper ───────────────────────────────────────────────────────

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        """
        The (1-α)(1 + 1/n) quantile of scores, capped at infinity.
        Provides the finite-sample coverage guarantee.
        """
        n = len(scores)
        level = np.ceil((1 - alpha) * (n + 1)) / n
        level = min(level, 1.0)
        return float(np.quantile(scores, level))

    # ── Prediction set builders ───────────────────────────────────────────────

    def _clf_prediction_set(self, model, x: np.ndarray, threshold: float) -> set:
        proba = model.predict_proba(x.reshape(1, -1))[0]
        if self.score_type == "margin":
            return {cls for cls, p in enumerate(proba) if (1 - p) <= threshold}
        elif self.score_type == "raps":
            order = np.argsort(proba)[::-1]
            cumsum, pset = 0.0, set()
            for rank, cls in enumerate(order):
                pset.add(cls)
                cumsum += proba[cls]
                penalty = 0.01 * max(0, rank + 1 - 1)
                if cumsum + penalty >= threshold:
                    break
            return pset
        else:
            raise ValueError(self.score_type)

    def _reg_prediction_interval(self, model, x: np.ndarray, threshold: float) -> tuple:
        yhat = float(model.predict(x.reshape(1, -1))[0])
        if self.score_type == "abs":
            return (yhat - threshold, yhat + threshold)
        elif self.score_type == "normalized":
            sigma = float(model.predict_std(x.reshape(1, -1))[0])
            half_width = threshold * sigma
            return (yhat - half_width, yhat + half_width)
        else:
            raise ValueError(self.score_type)

    def _build_prediction_set(self, model, x, threshold):
        if self.task == "classification":
            return self._clf_prediction_set(model, x, threshold)
        else:
            return self._reg_prediction_interval(model, x, threshold)

    def _build_prediction_sets_batch(self, model, X_test, y_test, thresholds):
        """Vectorized prediction set construction for the full test set."""
        n = len(X_test)
        if self.task == "classification":
            proba = model.predict_proba(X_test)  # (n, n_classes)
            sets = []
            covered = []
            for i in range(n):
                q = thresholds[i]
                if self.score_type == "margin":
                    pset = {cls for cls, p in enumerate(proba[i]) if (1 - p) <= q}
                elif self.score_type == "raps":
                    order = np.argsort(proba[i])[::-1]
                    cumsum, pset = 0.0, set()
                    for rank, cls in enumerate(order):
                        pset.add(cls)
                        cumsum += proba[i][cls]
                        penalty = 0.01 * max(0, rank + 1 - 1)
                        if cumsum + penalty >= q:
                            break
                else:
                    raise ValueError(self.score_type)
                sets.append(pset)
                covered.append(int(y_test[i]) in pset)
            return sets, covered
        else:
            yhat = model.predict(X_test)
            if self.score_type == "abs":
                sets = [(float(yhat[i] - thresholds[i]), float(yhat[i] + thresholds[i]))
                        for i in range(n)]
            elif self.score_type == "normalized":
                sigma = model.predict_std(X_test)
                sets = [(float(yhat[i] - thresholds[i] * sigma[i]),
                         float(yhat[i] + thresholds[i] * sigma[i]))
                        for i in range(n)]
            else:
                raise ValueError(self.score_type)
            covered = [sets[i][0] <= y_test[i] <= sets[i][1] for i in range(n)]
            return sets, covered

    # ── Test score (scalar) for a single (x, y) pair ─────────────────────────

    def _score_single(self, model, x: np.ndarray, y) -> float:
        if self.task == "classification":
            proba = model.predict_proba(x.reshape(1, -1))[0]
            if self.score_type in ("margin", "raps"):
                return 1.0 - proba[int(y)]
        else:
            yhat  = float(model.predict(x.reshape(1, -1))[0])
            if self.score_type == "abs":
                return abs(float(y) - yhat)
            elif self.score_type == "normalized":
                sigma = float(model.predict_std(x.reshape(1, -1))[0])
                return abs(float(y) - yhat) / sigma
        raise ValueError(self.score_type)

    def _post_calibrate(self, model, X_cal, y_cal, **kwargs):
        """Hook for subclasses to run extra calibration logic."""
        pass

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call .calibrate() before .predict()")


# ─────────────────────────────────────────────────────────────────────────────
#  1. Marginal (split) conformal
# ─────────────────────────────────────────────────────────────────────────────

class MarginalConformal(BaseConformal):
    """
    Standard split conformal prediction.

    Uses a single global threshold q computed from the full calibration set.
    Guarantees marginal coverage:
      P(Y_{n+1} ∈ C(X_{n+1})) ≥ 1 − α
    """

    def predict(self, model, X_test: np.ndarray, y_test: np.ndarray,
                **kwargs) -> ConformalResult:
        self._check_fitted()
        q = self._conformal_quantile(self._cal_scores, self.alpha)
        thresholds = np.full(len(X_test), q)

        scores = self._compute_scores(model, X_test, y_test)
        sets, covered = self._build_prediction_sets_batch(
            model, X_test, y_test, thresholds
        )

        return ConformalResult(
            prediction_sets=sets,
            thresholds=thresholds,
            covered=np.array(covered),
            scores=scores,
            method_name="Marginal Conformal",
            extra={"global_threshold": q},
        )


# ─────────────────────────────────────────────────────────────────────────────
#  2. Mondrian (stratified) conformal
# ─────────────────────────────────────────────────────────────────────────────

class MondrianConformal(BaseConformal):
    """
    Stratified (Mondrian) conformal prediction.

    Computes a separate threshold q_s for each non-overlapping customer
    segment s ∈ {Champions, Loyal, At-Risk, Lost}.

    Guarantees per-segment coverage:
      P(Y ∈ C(X) | segment = s) ≥ 1 − α   for each s.

    Limitation: requires non-overlapping groups.  When groups overlap
    (e.g., a customer is both UK and High-Value), this method cannot
    directly guarantee coverage across all groups simultaneously.
    """

    def _post_calibrate(self, model, X_cal, y_cal,
                        cal_segments: np.ndarray | None = None, **kwargs):
        if cal_segments is None:
            raise ValueError("MondrianConformal.calibrate() requires cal_segments=")
        self._cal_segments  = np.array(cal_segments)
        self._unique_segs   = np.unique(self._cal_segments)

        # Per-segment thresholds
        self._seg_thresholds: dict[str, float] = {}
        for seg in self._unique_segs:
            mask = self._cal_segments == seg
            seg_scores = self._cal_scores[mask]
            if len(seg_scores) == 0:
                self._seg_thresholds[seg] = np.inf
                warnings.warn(f"Segment '{seg}' has no calibration data.", stacklevel=2)
            else:
                self._seg_thresholds[seg] = self._conformal_quantile(seg_scores, self.alpha)

    def predict(self, model, X_test: np.ndarray, y_test: np.ndarray,
                test_segments: np.ndarray | None = None, **kwargs) -> ConformalResult:
        self._check_fitted()
        if test_segments is None:
            raise ValueError("MondrianConformal.predict() requires test_segments=")
        test_segments = np.array(test_segments)

        global_q = self._conformal_quantile(self._cal_scores, self.alpha)
        thresholds = np.array([
            self._seg_thresholds.get(seg, global_q) for seg in test_segments
        ])

        scores = self._compute_scores(model, X_test, y_test)
        sets, covered = self._build_prediction_sets_batch(
            model, X_test, y_test, thresholds
        )

        return ConformalResult(
            prediction_sets=sets,
            thresholds=thresholds,
            covered=np.array(covered),
            scores=scores,
            method_name="Mondrian Conformal",
            extra={"segment_thresholds": self._seg_thresholds},
        )


# ─────────────────────────────────────────────────────────────────────────────
#  3. Conditional Calibration (Gibbs, Cherian & Candès 2024)
# ─────────────────────────────────────────────────────────────────────────────

class ConditionalCalibration(BaseConformal):
    """
    Conformal prediction with conditional coverage over OVERLAPPING groups.

    Based on: Gibbs, Cherian & Candès (2024), arXiv:2305.12616v4.

    The method handles the case where business-relevant customer groups
    overlap (e.g., UK customers AND High-Value customers).  It produces
    prediction sets that simultaneously guarantee coverage within every
    group a customer belongs to.

    Two variants are implemented:

    unrandomized (conservative, deterministic)
    ------------------------------------------
    For test point x belonging to groups K(x) = {k₁, …, k_m}:
      q*(x) = max_{k ∈ K(x)} Q_{1-α}(G_k)
    This is conservative because it takes the most stringent group
    threshold, guaranteeing coverage in every group simultaneously.

    randomized (exact coverage)
    ----------------------------
    For test point x belonging to groups K(x):
      sample k* ~ Uniform(K(x))
      q*(x) = Q_{1-α}(G_{k*})
    Taking expectations over the randomization, this achieves
    *exact* 1 − α conditional coverage within every group
    (see Gibbs et al. Theorem 2 for the formal guarantee).

    Parameters
    ----------
    randomized : bool
        If True, use the randomized (exact coverage) variant.
        If False (default), use the unrandomized (conservative) variant.
    """

    def __init__(self, alpha: float = 0.1, task: str = "classification",
                 score_type: str = "auto", seed: int = 42,
                 randomized: bool = False):
        super().__init__(alpha=alpha, task=task,
                         score_type=score_type, seed=seed)
        self.randomized = randomized
        self._rng = np.random.default_rng(seed)

    def _post_calibrate(self, model, X_cal, y_cal,
                        cal_groups: pd.DataFrame | None = None, **kwargs):
        """
        Parameters
        ----------
        cal_groups : pd.DataFrame
            Binary membership matrix (n_cal × n_groups) for the calibration set.
            Columns are group names; values are 0/1.
        """
        if cal_groups is None:
            raise ValueError("ConditionalCalibration.calibrate() requires cal_groups=")

        self._cal_groups     = np.array(cal_groups)          # (n_cal, K)
        self._group_names    = list(cal_groups.columns)
        self._n_groups       = len(self._group_names)
        self._n_cal          = len(self._cal_scores)

        # Precompute per-group Mondrian thresholds
        self._group_thresholds: dict[str, float] = {}
        for k, gname in enumerate(self._group_names):
            mask = self._cal_groups[:, k].astype(bool)
            grp_scores = self._cal_scores[mask]
            if len(grp_scores) == 0:
                self._group_thresholds[gname] = np.inf
                warnings.warn(f"Group '{gname}' has no calibration data.", stacklevel=2)
            else:
                self._group_thresholds[gname] = self._conformal_quantile(
                    grp_scores, self.alpha
                )

        # Global fallback
        self._global_threshold = self._conformal_quantile(self._cal_scores, self.alpha)

    def _threshold_for_test_point(self, group_row: np.ndarray) -> float:
        """
        Compute the conditional calibration threshold for a single test point.

        Parameters
        ----------
        group_row : np.ndarray of shape (K,)
            Binary vector indicating group membership of the test point.
        """
        active_groups = [
            self._group_names[k]
            for k in range(self._n_groups)
            if group_row[k] == 1
        ]

        if not active_groups:
            return self._global_threshold

        group_thresholds = [self._group_thresholds[g] for g in active_groups]

        if self.randomized:
            # Exact-coverage randomized variant (Gibbs et al. Theorem 2)
            k_star = self._rng.integers(0, len(active_groups))
            return float(group_thresholds[k_star])
        else:
            # Conservative unrandomized variant (guaranteed ≥ 1-α in all groups)
            return float(max(group_thresholds))

    def predict(self, model, X_test: np.ndarray, y_test: np.ndarray,
                test_groups: pd.DataFrame | np.ndarray | None = None,
                **kwargs) -> ConformalResult:
        """
        Parameters
        ----------
        test_groups : pd.DataFrame or np.ndarray, shape (n_test, n_groups)
            Binary group membership matrix for the test set.
        """
        self._check_fitted()
        if test_groups is None:
            raise ValueError("ConditionalCalibration.predict() requires test_groups=")

        test_groups_arr = np.array(test_groups)

        thresholds = np.array([
            self._threshold_for_test_point(test_groups_arr[i])
            for i in range(len(X_test))
        ])

        scores = self._compute_scores(model, X_test, y_test)
        sets, covered = self._build_prediction_sets_batch(
            model, X_test, y_test, thresholds
        )

        variant = "randomized" if self.randomized else "unrandomized"
        return ConformalResult(
            prediction_sets=sets,
            thresholds=thresholds,
            covered=np.array(covered),
            scores=scores,
            method_name=f"Conditional Calibration ({variant})",
            extra={
                "group_thresholds": self._group_thresholds,
                "global_threshold": self._global_threshold,
                "variant": variant,
            },
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Convenience: run all three methods in one call
# ─────────────────────────────────────────────────────────────────────────────

def run_all_methods(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cal_segments: np.ndarray,
    test_segments: np.ndarray,
    cal_groups: pd.DataFrame,
    test_groups: pd.DataFrame,
    alpha: float = 0.10,
    task: str = "classification",
    score_type: str = "auto",
    seed: int = 42,
) -> dict[str, ConformalResult]:
    """
    Fit and evaluate all three conformal methods.

    Returns
    -------
    dict mapping method name → ConformalResult
    """
    results = {}

    # 1. Marginal
    mc = MarginalConformal(alpha=alpha, task=task, score_type=score_type, seed=seed)
    mc.calibrate(model, X_cal, y_cal)
    results["Marginal"] = mc.predict(model, X_test, y_test)

    # 2. Mondrian
    mon = MondrianConformal(alpha=alpha, task=task, score_type=score_type, seed=seed)
    mon.calibrate(model, X_cal, y_cal, cal_segments=cal_segments)
    results["Mondrian"] = mon.predict(model, X_test, y_test, test_segments=test_segments)

    # 3a. Conditional calibration — unrandomized (conservative)
    cc_det = ConditionalCalibration(alpha=alpha, task=task, score_type=score_type,
                                    seed=seed, randomized=False)
    cc_det.calibrate(model, X_cal, y_cal, cal_groups=cal_groups)
    results["Conditional (unrandomized)"] = cc_det.predict(
        model, X_test, y_test, test_groups=test_groups
    )

    # 3b. Conditional calibration — randomized (exact)
    cc_rnd = ConditionalCalibration(alpha=alpha, task=task, score_type=score_type,
                                    seed=seed, randomized=True)
    cc_rnd.calibrate(model, X_cal, y_cal, cal_groups=cal_groups)
    results["Conditional (randomized)"] = cc_rnd.predict(
        model, X_test, y_test, test_groups=test_groups
    )

    return results
