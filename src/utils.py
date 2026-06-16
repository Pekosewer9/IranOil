"""Utility functions shared across all pipeline scripts."""

import logging
from pathlib import Path

import pandas as pd

from config import (
    DATA_PROCESSED,
    DATA_RAW,
    OUTPUT_FIGURES,
    OUTPUT_TABLES,
    PROJECT_ROOT,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def log_step(message: str) -> None:
    """Emit a clean step marker."""
    logger.info(message)


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------
def ensure_directories() -> None:
    """Create all required output directories if they do not exist."""
    for d in [DATA_RAW, DATA_PROCESSED, OUTPUT_TABLES, OUTPUT_FIGURES]:
        d.mkdir(parents=True, exist_ok=True)
    log_step("All project directories ensured.")


# ---------------------------------------------------------------------------
# CSV / Excel I/O
# ---------------------------------------------------------------------------
def read_csv_date(
    path: Path,
    date_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Read a CSV file and auto-parse supplied date columns."""
    df = pd.read_csv(path)
    if date_cols:
        for col in date_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame as CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log_step(f"Saved CSV: {path}")


def save_excel(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame as Excel, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=False)
    log_step(f"Saved Excel: {path}")


# ---------------------------------------------------------------------------
# Significance & numeric helpers
# ---------------------------------------------------------------------------
def add_significance_stars(p_value: float) -> str:
    """Convert a p-value to significance stars."""
    if pd.isna(p_value):
        return ""
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def safe_numeric(series: pd.Series) -> pd.Series:
    """Coerce a series to numeric, forcing errors to NaN."""
    return pd.to_numeric(series, errors="coerce")


# ---------------------------------------------------------------------------
# Log-return calculation
# ---------------------------------------------------------------------------
def calc_log_return(
    df: pd.DataFrame,
    price_col: str,
    ret_col: str,
) -> pd.DataFrame:
    """Compute 100 * log(P_t / P_{t-1}) in-place.

    Raises
    ------
    ValueError
        If any non-NaN price is <= 0.
    """
    prices = df[price_col]
    if (prices.dropna() <= 0).any():
        raise ValueError(
            f"Column '{price_col}' contains non-positive prices — "
            "cannot compute log returns."
        )
    df[ret_col] = 100.0 * (prices / prices.shift(1)).apply("log")
    return df


# ---------------------------------------------------------------------------
# Event mapping
# ---------------------------------------------------------------------------
def map_to_next_trading_day(
    event_date: pd.Timestamp,
    trading_dates: pd.Series,
) -> tuple[pd.Timestamp, int]:
    """Map *event_date* to the next available trading day (>= event_date).

    Returns
    -------
    (trading_date, shift_days)
    """
    trading_dates = pd.Series(sorted(trading_dates.dropna().unique()))
    # Keep only dates >= event_date
    candidates = trading_dates[trading_dates >= event_date]
    if candidates.empty:
        raise ValueError(
            f"Event date {event_date.date()} is after all trading days."
        )
    trading_date = candidates.iloc[0]
    shift_days = (trading_date - event_date).days
    return trading_date, shift_days
