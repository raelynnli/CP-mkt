"""
evaluation.py
=============
Metrics, tables, and plots for comparing conformal prediction methods.

Key functions
-------------
coverage_table()        : overall + per-group coverage for all methods
conditional_coverage_gap() : max deviation from target per method
plot_coverage_by_group()   : grouped bar chart
plot_set_sizes()           : violin / box plots of interval widths
plot_threshold_distribution() : histogram of per-point thresholds
plot_coverage_vs_alpha()   : coverage-efficiency trade-off curve
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from .conformal import ConformalResult


# ── Colour palette (consistent across plots) ──────────────────────────────────
PALETTE = {
    "Marginal":                    "#4878CF",
    "Mondrian":                    "#6ACC65",
    "Conditional (unrandomized)":  "#D65F5F",
    "Conditional (randomized)":    "#B47CC7",
}
FALLBACK_COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _color(name: str, idx: int = 0) -> str:
    return PALETTE.get(name, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


# ─────────────────────────────────────────────────────────────────────────────
#  Coverage tables
# ─────────────────────────────────────────────────────────────────────────────

def coverage_table(
    results: dict[str, ConformalResult],
    y_test: np.ndarray,
    test_groups: pd.DataFrame,
    test_segments: np.ndarray,
    alpha: float = 0.10,
    task: str = "classification",
) -> pd.DataFrame:
    """
    Build a DataFrame showing empirical coverage and set size for each method,
    broken down overall and per group / segment.

    Rows: methods
    Columns: Overall coverage | Overall set size | per-group coverage | ...
    """
    rows = []
    target = 1 - alpha

    for name, res in results.items():
        row = {
            "Method":            name,
            "Overall Coverage":  round(res.empirical_coverage, 4),
            "Avg Set Size":      round(res.avg_set_size, 4),
            "Coverage Gap":      round(abs(res.empirical_coverage - target), 4),
        }

        # Per-segment coverage
        for seg in np.unique(test_segments):
            mask = test_segments == seg
            if mask.sum() == 0:
                continue
            cov = float(res.covered[mask].mean())
            row[f"Cov: {seg}"] = round(cov, 4)

        # Per-group coverage
        for gcol in test_groups.columns:
            mask = test_groups[gcol].values.astype(bool)
            if mask.sum() == 0:
                continue
            cov = float(res.covered[mask].mean())
            row[f"Cov: {gcol}"] = round(cov, 4)

        rows.append(row)

    df = pd.DataFrame(rows).set_index("Method")
    return df


def conditional_coverage_gap_table(
    results: dict[str, ConformalResult],
    test_groups: pd.DataFrame,
    test_segments: np.ndarray,
    alpha: float = 0.10,
) -> pd.DataFrame:
    """
    For each method, compute the maximum conditional coverage gap:
      max_{group g}  |empirical coverage in g  −  (1 − α)|

    A smaller gap means better conditional validity.
    """
    target = 1 - alpha
    rows = []
    for name, res in results.items():
        gaps = []

        # Segment gaps
        for seg in np.unique(test_segments):
            mask = test_segments == seg
            if mask.sum() < 5:
                continue
            cov = float(res.covered[mask].mean())
            gaps.append(abs(cov - target))

        # Group gaps
        for gcol in test_groups.columns:
            mask = test_groups[gcol].values.astype(bool)
            if mask.sum() < 5:
                continue
            cov = float(res.covered[mask].mean())
            gaps.append(abs(cov - target))

        rows.append({
            "Method":         name,
            "Max Cond. Gap":  round(max(gaps), 4) if gaps else np.nan,
            "Avg Cond. Gap":  round(np.mean(gaps), 4) if gaps else np.nan,
            "# Groups":       len(gaps),
        })

    return pd.DataFrame(rows).set_index("Method")


# ─────────────────────────────────────────────────────────────────────────────
#  Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_coverage_by_group(
    results: dict[str, ConformalResult],
    test_groups: pd.DataFrame,
    alpha: float = 0.10,
    figsize: tuple = (14, 5),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Grouped bar chart: empirical coverage per group, for each method.
    A horizontal dashed line marks the target 1 − α.
    """
    group_names = list(test_groups.columns)
    methods     = list(results.keys())
    target      = 1 - alpha

    # Compute per-group coverage
    data = {}
    for name, res in results.items():
        covs = []
        for gcol in group_names:
            mask = test_groups[gcol].values.astype(bool)
            cov  = float(res.covered[mask].mean()) if mask.sum() > 0 else np.nan
            covs.append(cov)
        data[name] = covs

    x     = np.arange(len(group_names))
    width = 0.18
    fig, ax = plt.subplots(figsize=figsize)

    for j, (name, covs) in enumerate(data.items()):
        offset = (j - len(methods) / 2 + 0.5) * width
        bars = ax.bar(x + offset, covs, width, label=name,
                      color=_color(name, j), alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, covs):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.004,
                        f"{val:.2f}", ha="center", va="bottom",
                        fontsize=7.5, rotation=60)

    ax.axhline(target, color="black", linestyle="--", linewidth=1.5,
               label=f"Target {target:.0%}")
    ax.set_xticks(x)
    ax.set_xticklabels(group_names, rotation=35, ha="right")
    ax.set_ylim(max(0, target - 0.15), 1.05)
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Coverage by Customer Group — All Conformal Methods")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_set_sizes(
    results: dict[str, ConformalResult],
    task: str = "classification",
    alpha: float = 0.10,
    figsize: tuple = (10, 5),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Box plots of prediction set sizes (classification) or interval widths
    (regression) for each method.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if task == "classification":
        sizes_data = {
            name: [len(s) for s in res.prediction_sets]
            for name, res in results.items()
        }
        ylabel = "Prediction Set Size  |C(x)|"
    else:
        sizes_data = {
            name: [u - l for l, u in res.prediction_sets]
            for name, res in results.items()
        }
        ylabel = "Interval Width (log-spend units)"

    positions = range(len(sizes_data))
    bp = ax.boxplot(
        sizes_data.values(),
        positions=list(positions),
        patch_artist=True,
        notch=False,
        widths=0.5,
    )
    for patch, (name, _) in zip(bp["boxes"], sizes_data.items()):
        patch.set_facecolor(_color(name, 0))
        patch.set_alpha(0.75)

    ax.set_xticks(list(positions))
    ax.set_xticklabels(list(sizes_data.keys()), rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Prediction Set Size Distribution  (α = {alpha})")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_threshold_distribution(
    results: dict[str, ConformalResult],
    alpha: float = 0.10,
    figsize: tuple = (10, 4),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Histogram of per-point thresholds q*(xᵢ) for each method.
    A global threshold (Marginal) produces a single spike;
    conditional methods produce wider distributions.
    """
    fig, axes = plt.subplots(1, len(results), figsize=figsize, sharey=False)
    if len(results) == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        thresholds = res.thresholds
        if np.all(thresholds == thresholds[0]):
            ax.axvline(thresholds[0], color=_color(name), linewidth=2)
            ax.text(thresholds[0], 0.5, f"  q = {thresholds[0]:.3f}",
                    transform=ax.get_xaxis_transform(), fontsize=9)
            ax.set_yticks([])
        else:
            ax.hist(thresholds, bins=30, color=_color(name), alpha=0.8,
                    edgecolor="white")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Threshold q*(x)")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    axes[0].set_ylabel("Count")
    fig.suptitle(f"Distribution of Per-Point Thresholds  (α = {alpha})", y=1.02)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_coverage_gap_by_group(
    results: dict[str, ConformalResult],
    test_groups: pd.DataFrame,
    test_segments: np.ndarray,
    alpha: float = 0.10,
    figsize: tuple = (12, 5),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Heatmap of |coverage − (1−α)| per method × group.
    Darker = larger gap (worse conditional coverage).
    """
    target = 1 - alpha
    all_labels  = list(np.unique(test_segments)) + list(test_groups.columns)
    method_names = list(results.keys())

    matrix = np.zeros((len(method_names), len(all_labels)))

    for i, (name, res) in enumerate(results.items()):
        for j, label in enumerate(all_labels):
            if label in test_groups.columns:
                mask = test_groups[label].values.astype(bool)
            else:
                mask = test_segments == label
            if mask.sum() < 5:
                matrix[i, j] = np.nan
                continue
            cov = float(res.covered[mask].mean())
            matrix[i, j] = abs(cov - target)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.15)
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(method_names)))
    ax.set_yticklabels(method_names, fontsize=9)
    plt.colorbar(im, ax=ax, label="|Coverage − Target|")

    for i in range(len(method_names)):
        for j in range(len(all_labels)):
            val = matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if val > 0.08 else "black")

    ax.set_title(f"Conditional Coverage Gap Heatmap  |Ĉ − (1−α)|  (α = {alpha})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_coverage_vs_alpha(
    model,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cal_segments: np.ndarray,
    test_segments: np.ndarray,
    cal_groups: pd.DataFrame,
    test_groups: pd.DataFrame,
    task: str = "classification",
    alpha_grid: np.ndarray | None = None,
    figsize: tuple = (8, 5),
    save_path: str | None = None,
) -> plt.Figure:
    """
    Coverage vs α trade-off: shows how empirical coverage tracks
    the theoretical guarantee 1 − α for each method.
    """
    from .conformal import (
        MarginalConformal, MondrianConformal, ConditionalCalibration
    )

    if alpha_grid is None:
        alpha_grid = np.linspace(0.05, 0.40, 15)

    method_configs = [
        ("Marginal",                   MarginalConformal,        {}),
        ("Mondrian",                   MondrianConformal,        {}),
        ("Conditional (unrandomized)", ConditionalCalibration,   {"randomized": False}),
    ]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot([0, 1], [1, 0], "k--", linewidth=1, alpha=0.5, label="Ideal (1−α)")

    for method_name, Cls, init_kwargs in method_configs:
        coverages = []
        for a in alpha_grid:
            clf = Cls(alpha=a, task=task, **init_kwargs)
            if isinstance(clf, MondrianConformal):
                clf.calibrate(model, X_cal, y_cal, cal_segments=cal_segments)
                res = clf.predict(model, X_test, y_test, test_segments=test_segments)
            elif isinstance(clf, ConditionalCalibration):
                clf.calibrate(model, X_cal, y_cal, cal_groups=cal_groups)
                res = clf.predict(model, X_test, y_test, test_groups=test_groups)
            else:
                clf.calibrate(model, X_cal, y_cal)
                res = clf.predict(model, X_test, y_test)
            coverages.append(res.empirical_coverage)

        ax.plot(alpha_grid, coverages, "o-", label=method_name,
                color=_color(method_name), markersize=5)

    ax.set_xlabel("Miscoverage Level α")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Coverage vs. α — All Methods")
    ax.legend()
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def print_summary(
    results: dict[str, ConformalResult],
    alpha: float = 0.10,
) -> None:
    """Print a concise text summary of all results."""
    target = 1 - alpha
    print(f"\n{'='*60}")
    print(f"  Conformal Prediction Results   (target coverage = {target:.0%})")
    print(f"{'='*60}")
    print(f"{'Method':<35} {'Coverage':>10} {'Set Size':>10} {'Δ from target':>14}")
    print(f"{'-'*60}")
    for name, res in results.items():
        cov   = res.empirical_coverage
        ssize = res.avg_set_size
        delta = cov - target
        sign  = "↑" if delta > 0 else "↓"
        print(f"{name:<35} {cov:>10.4f} {ssize:>10.4f}  {sign}{abs(delta):>12.4f}")
    print(f"{'='*60}\n")
