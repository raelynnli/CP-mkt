"""
data_loader.py
==============
Loads the Online Retail II dataset from UCI or, if the network is unavailable,
generates a statistically faithful synthetic replica.

Online Retail II reference:
  Chen, D. (2019). Online Retail II. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5CG6D
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ── UCI download URL ──────────────────────────────────────────────────────────
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases"
    "/00502/online_retail_II.xlsx"
)

# ── Public API ────────────────────────────────────────────────────────────────

def load_data(filepath: str | None = None, n_customers: int = 2_000, seed: int = 42) -> pd.DataFrame:
    """
    Return a transaction-level DataFrame with the same schema as Online Retail II.

    Priority order:
      1. `filepath` if provided and the file exists.
      2. Cached download at ``data/online_retail_ii.xlsx``.
      3. UCI download (requires network).
      4. Synthetic replica.

    Parameters
    ----------
    filepath : str or None
        Path to a local copy of the xlsx file.
    n_customers : int
        Number of synthetic customers (only used in fallback mode).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: Invoice, StockCode, Description, Quantity, InvoiceDate,
                 Price, Customer ID, Country
    """
    # 1 – user-supplied path
    if filepath and Path(filepath).exists():
        return _read_xlsx(filepath)

    # 2 – cached file
    cache = Path("data/online_retail_ii.xlsx")
    if cache.exists():
        return _read_xlsx(str(cache))

    # 3 – try downloading
    downloaded = _try_download(str(cache))
    if downloaded:
        return _read_xlsx(downloaded)

    # 4 – synthetic fallback
    warnings.warn(
        "Could not load real dataset — using synthetic Online Retail II replica.\n"
        "To use real data: download from https://doi.org/10.24432/C5CG6D and pass "
        "the path via load_data(filepath='...').",
        UserWarning,
        stacklevel=2,
    )
    return generate_synthetic_retail(n_customers=n_customers, seed=seed)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _read_xlsx(path: str) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def _try_download(save_path: str) -> str | None:
    import urllib.request
    Path("data").mkdir(exist_ok=True)
    try:
        urllib.request.urlretrieve(UCI_URL, save_path)
        return save_path
    except Exception as exc:
        warnings.warn(f"UCI download failed ({exc}).", UserWarning, stacklevel=3)
        return None


# ── Synthetic data generator ──────────────────────────────────────────────────

def generate_synthetic_retail(n_customers: int = 2_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic transaction data that mirrors Online Retail II's
    statistical properties:
      • Pareto-heavy customer value distribution (few heavy buyers)
      • Realistic country mix (UK dominant)
      • Lognormal unit prices and negative-binomial quantities
      • ~2 years of data (Dec 2009 – Dec 2011)

    Parameters
    ----------
    n_customers : int
    seed : int

    Returns
    -------
    pd.DataFrame  (sorted by InvoiceDate)
    """
    rng = np.random.default_rng(seed)

    # ── Country distribution (mirrors real dataset) ───────────────────────────
    countries = [
        "United Kingdom", "Germany", "France", "EIRE",
        "Spain", "Netherlands", "Belgium", "Switzerland",
        "Portugal", "Australia",
    ]
    country_probs_raw = [0.85, 0.034, 0.027, 0.022, 0.010,
                         0.010, 0.008, 0.008, 0.007, 0.006]
    s = sum(country_probs_raw)
    country_probs = [p / s for p in country_probs_raw]

    # ── Per-customer latent parameters ────────────────────────────────────────
    customer_ids = np.arange(10_000, 10_000 + n_customers)
    customer_country = rng.choice(countries, size=n_customers, p=country_probs)

    # Pareto-style heterogeneity in purchase frequency
    freq_lambda  = np.exp(rng.normal(1.8, 1.0, n_customers)).clip(0.3, 30)
    price_mu     = rng.normal(2.5, 0.6, n_customers)   # log-mean unit price
    qty_r        = rng.uniform(1.5, 4.0, n_customers)  # neg-binomial size

    # ── Build transaction records ─────────────────────────────────────────────
    start = pd.Timestamp("2009-12-01")
    end   = pd.Timestamp("2011-12-09")
    total_days = (end - start).days

    stock_codes = [f"S{i}" for i in rng.integers(10_000, 99_999, 5_000)]
    descriptions = [f"PRODUCT_{i}" for i in range(5_000)]

    records = []
    invoice_no = 536_365

    for i, cid in enumerate(customer_ids):
        n_orders = max(1, rng.poisson(freq_lambda[i]))
        day_offsets = np.sort(rng.choice(total_days, size=n_orders, replace=False))

        for day in day_offsets:
            date = start + pd.Timedelta(days=int(day))
            n_lines = max(1, rng.poisson(2.5))

            for _ in range(n_lines):
                qty   = max(1, int(rng.negative_binomial(qty_r[i], 0.35)))
                price = round(float(np.exp(rng.normal(price_mu[i], 0.35))), 2)
                price = max(0.01, price)

                sk_idx = rng.integers(0, 5_000)
                records.append({
                    "Invoice":     str(invoice_no),
                    "StockCode":   stock_codes[sk_idx],
                    "Description": descriptions[sk_idx],
                    "Quantity":    qty,
                    "InvoiceDate": date,
                    "Price":       price,
                    "Customer ID": int(cid),
                    "Country":     customer_country[i],
                })
            invoice_no += 1

    df = (
        pd.DataFrame(records)
        .sort_values("InvoiceDate")
        .reset_index(drop=True)
    )
    return df
