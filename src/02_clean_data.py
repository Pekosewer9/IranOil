"""Clean raw data, compute log returns, and produce model_daily.csv.

Usage
-----
    python src/02_clean_data.py

Required inputs:
    data_raw/fred_wti_brent.csv  (from EIA XLS or FRED download)

Optional:
    data_raw/yahoo_cl_f.csv
    data_raw/controls_raw.csv

Outputs:
    data_processed/oil_prices_clean.csv
    data_processed/model_daily.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import DATA_PROCESSED, DATA_RAW
from utils import (
    calc_log_return,
    ensure_directories,
    log_step,
    read_csv_date,
    safe_numeric,
    save_csv,
)


def load_oil_prices() -> pd.DataFrame:
    """Load and merge FRED/EIA WTI/Brent and (optionally) Yahoo CL=F."""
    fred_path = DATA_RAW / "fred_wti_brent.csv"
    if not fred_path.exists():
        raise FileNotFoundError(
            f"{fred_path} missing. Run 00_prepare_eia_data.py or 01_download_data.py first."
        )

    oil = read_csv_date(fred_path, date_cols=["date"])
    log_step(f"Loaded price data: {len(oil)} rows")

    # Preserve data_source if exists, else mark as unknown
    if "data_source" not in oil.columns:
        oil["data_source"] = "unknown"

    # Merge Yahoo CL=F if available
    yahoo_path = DATA_RAW / "yahoo_cl_f.csv"
    if yahoo_path.exists():
        yahoo = read_csv_date(yahoo_path, date_cols=["date"])
        if "cl_close" in yahoo.columns:
            oil = oil.merge(yahoo[["date", "cl_close"]], on="date", how="left")
            log_step(f"Merged Yahoo CL=F: {yahoo['cl_close'].notna().sum()} non-null")
        else:
            log_step("[WARNING] Yahoo cl_close column not found — skipping merge.")
    else:
        log_step("[INFO] yahoo_cl_f.csv not found. Pipeline continues without CL=F.")

    # Convert price columns to numeric
    for col in ["wti_price", "brent_price", "cl_close"]:
        if col in oil.columns:
            oil[col] = safe_numeric(oil[col])

    oil = oil.sort_values("date").reset_index(drop=True)
    oil = oil.dropna(subset=["wti_price", "brent_price"], how="all")

    return oil


def compute_returns(oil: pd.DataFrame) -> pd.DataFrame:
    """Compute log returns for all price columns, plus lagged returns."""
    price_ret_pairs = [
        ("wti_price", "wti_ret"),
        ("brent_price", "brent_ret"),
    ]
    if "cl_close" in oil.columns and oil["cl_close"].notna().sum() > 0:
        price_ret_pairs.append(("cl_close", "cl_ret"))

    for price_col, ret_col in price_ret_pairs:
        mask = oil[price_col].notna() & (oil[price_col] > 0)
        oil[ret_col] = np.nan
        if mask.sum() > 1:
            oil.loc[mask, ret_col] = (
                100.0
                * np.log(oil.loc[mask, price_col])
                .diff()
                .fillna(np.nan)
            )
        log_step(f"Computed {ret_col}: {oil[ret_col].notna().sum()} non-null values")

    # Lagged returns
    for col in ["brent_ret", "wti_ret"]:
        if col in oil.columns:
            oil[f"{col}_lag1"] = oil[col].shift(1)
    if "cl_ret" in oil.columns:
        oil["cl_ret_lag1"] = oil["cl_ret"].shift(1)

    return oil


def merge_controls(oil: pd.DataFrame) -> pd.DataFrame:
    """Merge control variables and compute their returns / levels."""
    controls_path = DATA_RAW / "controls_raw.csv"
    if not controls_path.exists():
        log_step("[INFO] controls_raw.csv not found. Skipping control variables.")
        for col in ["sp500_ret", "vix_level", "vix_ret", "dxy_ret"]:
            oil[col] = np.nan
        return oil

    controls = read_csv_date(controls_path, date_cols=["date"])
    oil = oil.merge(controls, on="date", how="left")

    if "sp500" in oil.columns:
        oil["sp500"] = safe_numeric(oil["sp500"])
        mask = oil["sp500"].notna() & (oil["sp500"] > 0)
        oil["sp500_ret"] = np.nan
        if mask.sum() > 1:
            oil.loc[mask, "sp500_ret"] = 100.0 * np.log(oil.loc[mask, "sp500"]).diff()

    if "vix" in oil.columns:
        oil["vix"] = safe_numeric(oil["vix"])
        oil["vix_level"] = oil["vix"]
        mask = oil["vix"].notna() & (oil["vix"] > 0)
        oil["vix_ret"] = np.nan
        if mask.sum() > 1:
            oil.loc[mask, "vix_ret"] = 100.0 * np.log(oil.loc[mask, "vix"]).diff()

    if "dxy" in oil.columns:
        oil["dxy"] = safe_numeric(oil["dxy"])
        mask = oil["dxy"].notna() & (oil["dxy"] > 0)
        oil["dxy_ret"] = np.nan
        if mask.sum() > 1:
            oil.loc[mask, "dxy_ret"] = 100.0 * np.log(oil.loc[mask, "dxy"]).diff()

    log_step("Merged and transformed control variables.")
    return oil


def build_model_daily(oil: pd.DataFrame) -> pd.DataFrame:
    """Construct the final model_daily table with required columns."""
    df = oil.copy()

    # Drop rows where all returns are NaN (first row after diff)
    ret_cols = [c for c in ["brent_ret", "wti_ret", "cl_ret"] if c in df.columns]
    df = df.dropna(subset=ret_cols, how="all").reset_index(drop=True)

    # Add trading index (sequential integer)
    df["trading_index"] = range(len(df))

    # Placeholder columns
    df["event_any"] = 0
    for col in ["sp500_ret", "vix_level", "vix_ret", "dxy_ret"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["cl_close", "cl_ret", "cl_ret_lag1"]:
        if col not in df.columns:
            df[col] = np.nan

    # Ensure data_source is present
    if "data_source" not in df.columns:
        df["data_source"] = "unknown"

    required_cols = [
        "date", "trading_index",
        "brent_price", "wti_price", "cl_close",
        "brent_ret", "wti_ret", "cl_ret",
        "brent_ret_lag1", "wti_ret_lag1", "cl_ret_lag1",
        "sp500_ret", "vix_level", "vix_ret", "dxy_ret",
        "event_any", "data_source",
    ]
    keep = [c for c in required_cols if c in df.columns]
    df = df[keep]

    return df


def main() -> None:
    ensure_directories()

    # --- Load --------------------------------------------------------------
    log_step("Loading raw oil price data...")
    oil = load_oil_prices()

    # --- Compute returns ---------------------------------------------------
    log_step("Computing log returns...")
    oil = compute_returns(oil)

    # --- Merge controls ----------------------------------------------------
    log_step("Merging control variables...")
    oil = merge_controls(oil)

    # --- Save intermediate -------------------------------------------------
    save_csv(oil, DATA_PROCESSED / "oil_prices_clean.csv")

    # --- Build model_daily -------------------------------------------------
    log_step("Building model_daily.csv...")
    model = build_model_daily(oil)
    model_path = DATA_PROCESSED / "model_daily.csv"
    save_csv(model, model_path)

    # --- Summary -----------------------------------------------------------
    log_step(f"Date range: {model['date'].min().date()} → {model['date'].max().date()}")
    log_step(f"Trading days: {len(model)}")
    log_step(f"Brent return non-null: {model['brent_ret'].notna().sum()}")
    log_step(f"WTI return non-null:   {model['wti_ret'].notna().sum()}")
    log_step(f"Data source: {oil['data_source'].iloc[0] if 'data_source' in oil.columns else 'N/A'}")
    log_step("02_clean_data.py finished.")


if __name__ == "__main__":
    main()
