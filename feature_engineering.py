"""
feature_engineering.py
=======================
Transforms raw Online Retail II transactions into a customer-level
feature matrix ready for conformal prediction experiments.

Pipeline
--------
1. Clean raw transactions (remove cancellations, missing customers, bad prices).
2. Split timeline into observation window and label window.
3. Compute RFM + behavioural features on the observation window.
4. Compute labels on the label window:
     - regression  : total spend in the label window (CLV proxy)
     - classification : churn  (1 = no purchase in label window)
5. Assign customer segments (RFM quintile-based) for Mondrian calibration.
6. Assign overlapping group memberships for conditional calibration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ── Constants ─────────────────────────────────────────────────────────────────
OBS_DAYS   = 365   # observation window length (days)
LABEL_DAYS = 90    # prediction horizon (days)
MIN_ORDERS = 2     # minimum purchases in observation window to include customer


# ── Public API ────────────────────────────────────────────────────────────────

def build_customer_dataset(
    df_raw: pd.DataFrame,
    obs_days:   int = OBS_DAYS,
    label_days: int = LABEL_DAYS,
    min_orders: int = MIN_ORDERS,
    scale_features: bool = True,
    segmentation: str = "y_independent",
) -> dict:
    """
    Full feature-engineering pipeline.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Raw transactions from data_loader.
    obs_days : int
        Length (days) of observation window.
    label_days : int
        Length (days) of label window following the observation window.
    min_orders : int
        Minimum number of distinct invoices in the observation window.
    scale_features : bool
        If True, StandardScale numeric features (scaler is returned).
    segmentation : {"y_independent", "rfm"}
        Strategy for assigning customer segments / overlapping groups.
          - "rfm"           : (legacy) splits on recency / frequency / monetary.
                              These features are strong predictors of Y, so the
                              segment label ends up tightly correlated with Y;
                              within-segment scores are dominated by rare
                              "wrong" predictions, destabilising Mondrian
                              per-segment thresholds.
          - "y_independent" : (default) splits on geography (uk_flag),
                              order-shape (avg_items_per_order, std_order_value),
                              and tenure (purchase_span). These describe HOW
                              a customer buys rather than how recently or how
                              much, so segments are only weakly correlated
                              with Y while remaining business-meaningful.

    Returns
    -------
    dict with keys:
        'X'           : pd.DataFrame  — feature matrix (customers × features)
        'y_reg'       : pd.Series     — regression label (future spend)
        'y_clf'       : pd.Series     — classification label (churn 0/1)
        'segments'    : pd.Series     — segment label (non-overlapping)
        'groups'      : pd.DataFrame  — binary group memberships (overlapping)
        'customer_ids': pd.Index
        'feature_names': list[str]
        'scaler'      : fitted StandardScaler or None
        'split_date'  : pd.Timestamp  (end of observation window)
        'label_end'   : pd.Timestamp  (end of label window)
        'segmentation': str           — strategy used
    """
    if segmentation not in ("rfm", "y_independent"):
        raise ValueError(
            f"segmentation must be 'rfm' or 'y_independent', got '{segmentation}'"
        )

    df = _clean(df_raw)
    split_date, label_end = _get_dates(df, obs_days, label_days)

    obs_df   = df[df["InvoiceDate"] < split_date]
    label_df = df[(df["InvoiceDate"] >= split_date) & (df["InvoiceDate"] < label_end)]

    # Customers with enough history in observation window
    order_counts = obs_df.groupby("Customer ID")["Invoice"].nunique()
    eligible = order_counts[order_counts >= min_orders].index

    obs_df   = obs_df[obs_df["Customer ID"].isin(eligible)]
    label_df = label_df[label_df["Customer ID"].isin(eligible)]

    # Feature matrix
    X = _compute_rfm_features(obs_df, split_date)

    # Labels
    future_spend = (
        label_df.groupby("Customer ID")["Revenue"].sum()
        .reindex(X.index, fill_value=0.0)
    )
    y_reg = np.log1p(future_spend)                 # log-spend (variance stabilisation)
    y_clf = (future_spend == 0).astype(int)        # churn: no purchase in label window

    # Segments & group memberships
    if segmentation == "rfm":
        segments = _assign_rfm_segment(X)
        groups   = _assign_overlapping_groups(X, segments)
    else:  # "y_independent"
        segments = _assign_y_independent_segment(X)
        groups   = _assign_y_independent_groups(X, segments)

    # (Optional) scale
    scaler = None
    X_out  = X.copy()
    if scale_features:
        scaler = StandardScaler()
        X_out[X.columns] = scaler.fit_transform(X)

    return {
        "X":            X_out,
        "y_reg":        y_reg,
        "y_clf":        y_clf,
        "segments":     segments,
        "groups":       groups,
        "customer_ids": X.index,
        "feature_names": list(X.columns),
        "scaler":       scaler,
        "split_date":   split_date,
        "label_end":    label_end,
        "segmentation": segmentation,
    }


# ── Cleaning ──────────────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove cancellations, returns, missing customers, and bad values."""
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Drop rows without CustomerID
    df = df.dropna(subset=["Customer ID"])
    df["Customer ID"] = df["Customer ID"].astype(int)

    # Remove cancellations (Invoice starts with 'C')
    df = df[~df["Invoice"].astype(str).str.startswith("C")]

    # Remove bad prices / quantities
    df = df[(df["Price"] > 0) & (df["Quantity"] > 0)]

    # Revenue per line
    df["Revenue"] = df["Price"] * df["Quantity"]

    return df.reset_index(drop=True)


# ── Date helpers ──────────────────────────────────────────────────────────────

def _get_dates(df: pd.DataFrame, obs_days: int, label_days: int):
    max_date   = df["InvoiceDate"].max()
    label_end  = max_date
    split_date = label_end  - pd.Timedelta(days=label_days)
    obs_start  = split_date - pd.Timedelta(days=obs_days)
    df_trimmed = df[df["InvoiceDate"] >= obs_start]   # (not used here, trimmed upstream)
    return split_date, label_end


# ── RFM + behavioural features ────────────────────────────────────────────────

def _compute_rfm_features(obs_df: pd.DataFrame, split_date: pd.Timestamp) -> pd.DataFrame:
    """
    Compute 10 customer-level features.

    RFM core
    --------
    recency      : days since last purchase (smaller = more recent)
    frequency    : number of distinct invoices
    monetary     : total revenue

    Extended behavioural
    --------------------
    avg_order_value    : monetary / frequency
    std_order_value    : std dev of per-invoice revenue
    avg_items_per_order: avg distinct stock codes per invoice
    inter_purchase_time: avg days between consecutive orders
    purchase_span      : days between first and last purchase
    uk_flag            : 1 if predominantly UK, 0 otherwise
    country_diversity  : number of distinct countries
    """
    grp = obs_df.groupby("Customer ID")

    # Recency
    last_purchase = grp["InvoiceDate"].max()
    recency = (split_date - last_purchase).dt.days

    # Frequency & monetary
    frequency = grp["Invoice"].nunique()
    monetary  = grp["Revenue"].sum()

    # Per-invoice revenue stats
    inv_rev = obs_df.groupby(["Customer ID", "Invoice"])["Revenue"].sum().reset_index()
    inv_stats = inv_rev.groupby("Customer ID")["Revenue"].agg(
        avg_order_value="mean",
        std_order_value="std",
    ).fillna(0)

    # Items per order
    inv_items = obs_df.groupby(["Customer ID", "Invoice"])["StockCode"].nunique().reset_index()
    avg_items = inv_items.groupby("Customer ID")["StockCode"].mean().rename("avg_items_per_order")

    # Inter-purchase time
    def _ipt(dates):
        s = dates.sort_values()
        if len(s) < 2:
            return 0.0
        return (s.diff().dt.days.dropna()).mean()

    ipt = grp["InvoiceDate"].apply(_ipt).rename("inter_purchase_time")

    # Purchase span
    first_purchase = grp["InvoiceDate"].min()
    span = ((last_purchase - first_purchase).dt.days).rename("purchase_span")

    # Country flags
    def _dominant_country(countries):
        vc = countries.value_counts()
        return 1 if (len(vc) > 0 and vc.index[0] == "United Kingdom") else 0

    uk_flag = grp["Country"].apply(_dominant_country).rename("uk_flag")
    n_countries = grp["Country"].nunique().rename("country_diversity")

    feat = pd.concat(
        [recency.rename("recency"), frequency.rename("frequency"),
         np.log1p(monetary).rename("log_monetary"),
         inv_stats, avg_items, ipt, span, uk_flag, n_countries],
        axis=1,
    ).fillna(0)

    return feat


# ── Customer segmentation ─────────────────────────────────────────────────────

def _assign_rfm_segment(X: pd.DataFrame) -> pd.Series:
    """
    Assign each customer to one of four non-overlapping RFM segments.

    Segments (based on median splits):
        Champions  : low recency  & high frequency & high monetary
        Loyal      : moderate recency & moderate-high frequency
        At-Risk    : high recency (haven't bought recently)
        Lost       : very high recency & low frequency
    """
    r_med = X["recency"].median()
    f_med = X["frequency"].median()
    m_med = X["log_monetary"].median()

    conditions = [
        (X["recency"] <= r_med) & (X["frequency"] > f_med) & (X["log_monetary"] > m_med),
        (X["recency"] <= r_med) & ((X["frequency"] > f_med) | (X["log_monetary"] > m_med)),
        (X["recency"] >  r_med) & (X["frequency"] > f_med),
    ]
    choices = ["Champions", "Loyal", "At-Risk"]
    seg = pd.Series(
        np.select(conditions, choices, default="Lost"),
        index=X.index,
        name="segment",
    )
    return seg


def _assign_overlapping_groups(X: pd.DataFrame, segments: pd.Series) -> pd.DataFrame:
    """
    Create a binary membership matrix for OVERLAPPING groups.
    These groups are used in Gibbs et al. conditional calibration.

    Groups
    ------
    G_UK         : UK-based customers
    G_NonUK      : Non-UK customers
    G_HighFreq   : frequency > median
    G_HighValue  : log_monetary > median
    G_Recent     : recency < median (recently active)
    G_Champions  : RFM Champions segment
    G_AtRisk     : At-Risk or Lost segment

    A customer can belong to multiple groups simultaneously,
    e.g. G_UK ∩ G_HighFreq ∩ G_HighValue.
    """
    r_med = X["recency"].median()
    f_med = X["frequency"].median()
    m_med = X["log_monetary"].median()

    groups = pd.DataFrame(index=X.index)
    groups["G_UK"]        = (X["uk_flag"] == 1).astype(int)
    groups["G_NonUK"]     = (X["uk_flag"] == 0).astype(int)
    groups["G_HighFreq"]  = (X["frequency"] > f_med).astype(int)
    groups["G_HighValue"] = (X["log_monetary"] > m_med).astype(int)
    groups["G_Recent"]    = (X["recency"] < r_med).astype(int)
    groups["G_Champions"] = (segments == "Champions").astype(int)
    groups["G_AtRisk"]    = (segments.isin(["At-Risk", "Lost"])).astype(int)

    return groups


# ── Y-independent segmentation (recommended) ─────────────────────────────────
#
# Rationale
# ---------
# Mondrian conformal prediction guarantees P(Y ∈ C(X) | segment = s) ≥ 1−α as
# long as segment(x) is a function of x, but EFFICIENCY suffers when segments
# are derived from features that are themselves strong predictors of Y
# (recency / frequency / monetary). In that regime the model is near-certain
# within each segment, nonconformity scores collapse near zero, and the
# (1−α) per-segment quantile is dominated by a handful of "wrong" outliers,
# destabilising the Mondrian thresholds.
#
# The functions below build segments / groups from features that are only
# weakly tied to Y:
#   • geography           — uk_flag, country_diversity (intrinsic to customer)
#   • order shape         — avg_items_per_order, std_order_value (HOW they buy)
#   • tenure              — purchase_span (length of relationship)
# These are still functions of X, so Mondrian validity is preserved, but the
# resulting segments are not crude proxies for Y.

def _assign_y_independent_segment(X: pd.DataFrame) -> pd.Series:
    """
    Assign each customer to one of four non-overlapping segments based on
    geography and order shape — features only weakly correlated with future
    spend / churn.

    Segments
    --------
        UK_Diverse   : UK customer, broad product mix per order
        UK_Focused   : UK customer, narrow product mix per order
        Intl_Diverse : non-UK customer, broad product mix per order
        Intl_Focused : non-UK customer, narrow product mix per order
    """
    items_med = X["avg_items_per_order"].median()

    conditions = [
        (X["uk_flag"] == 1) & (X["avg_items_per_order"] >  items_med),
        (X["uk_flag"] == 1) & (X["avg_items_per_order"] <= items_med),
        (X["uk_flag"] == 0) & (X["avg_items_per_order"] >  items_med),
    ]
    choices = ["UK_Diverse", "UK_Focused", "Intl_Diverse"]
    seg = pd.Series(
        np.select(conditions, choices, default="Intl_Focused"),
        index=X.index,
        name="segment",
    )
    return seg


def _assign_y_independent_groups(X: pd.DataFrame, segments: pd.Series) -> pd.DataFrame:
    """
    Overlapping group memberships built from features only weakly correlated
    with Y. Used by ConditionalCalibration (Gibbs et al. 2024).

    Groups
    ------
    G_UK             : UK-based customer
    G_NonUK          : non-UK customer
    G_Diverse        : avg_items_per_order > median (broad basket)
    G_Focused        : avg_items_per_order ≤ median (narrow basket)
    G_HighVolatility : std_order_value      > median (uneven spend per order)
    G_LongTenure     : purchase_span        > median (long relationship)
    G_MultiCountry   : ordered from > 1 country in obs window
    """
    items_med = X["avg_items_per_order"].median()
    std_med   = X["std_order_value"].median()
    span_med  = X["purchase_span"].median()

    groups = pd.DataFrame(index=X.index)
    groups["G_UK"]             = (X["uk_flag"] == 1).astype(int)
    groups["G_NonUK"]          = (X["uk_flag"] == 0).astype(int)
    groups["G_Diverse"]        = (X["avg_items_per_order"] >  items_med).astype(int)
    groups["G_Focused"]        = (X["avg_items_per_order"] <= items_med).astype(int)
    groups["G_HighVolatility"] = (X["std_order_value"]     >  std_med).astype(int)
    groups["G_LongTenure"]     = (X["purchase_span"]       >  span_med).astype(int)
    groups["G_MultiCountry"]   = (X["country_diversity"]   >  1).astype(int)

    return groups


# ── Utility ───────────────────────────────────────────────────────────────────

def summarise_dataset(data: dict) -> pd.DataFrame:
    """Print a concise summary of the built dataset."""
    X, y_reg, y_clf, segs, groups = (
        data["X"], data["y_reg"], data["y_clf"],
        data["segments"], data["groups"],
    )
    rows = {
        "n_customers":       len(X),
        "churn_rate (%)":    round(y_clf.mean() * 100, 1),
        "median_log_spend":  round(y_reg[y_clf == 0].median(), 3),
        "obs_window_end":    str(data["split_date"].date()),
        "label_window_end":  str(data["label_end"].date()),
    }
    seg_counts = segs.value_counts().to_dict()
    rows.update({f"segment:{k}": v for k, v in seg_counts.items()})

    group_sizes = groups.sum().to_dict()
    rows.update({f"group:{k}": v for k, v in group_sizes.items()})

    return pd.Series(rows).to_frame("value")
