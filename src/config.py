"""Global configuration for the oil-conflict event study project."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project roots
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_PROCESSED = PROJECT_ROOT / "data_processed"
OUTPUT_TABLES = PROJECT_ROOT / "output" / "tables"
OUTPUT_FIGURES = PROJECT_ROOT / "output" / "figures"

# ---------------------------------------------------------------------------
# Date range for data download
# ---------------------------------------------------------------------------
START_DATE = "2025-01-01"
END_DATE = None  # None means "up to today"

# ---------------------------------------------------------------------------
# Main return series & market proxy
# ---------------------------------------------------------------------------
MAIN_RET_COL = "brent_ret"
MARKET_RET_COL = "wti_ret"

# Alternative oil return columns for robustness checks
OIL_RET_COLS = ["brent_ret", "wti_ret", "cl_ret"]

# ---------------------------------------------------------------------------
# Event-study windows
# ---------------------------------------------------------------------------
ESTIMATION_WINDOW = (-120, -20)
MIN_ESTIMATION_OBS = 60

EVENT_WINDOWS = {
    "0_1": (0, 1),
    "m1_3": (-1, 3),
    "m3_5": (-3, 5),
}

# ---------------------------------------------------------------------------
# Regression settings
# ---------------------------------------------------------------------------
HAC_LAGS = 3

DEFAULT_CONTROLS = [
    "brent_ret_lag1",
    "wti_ret",
    "sp500_ret",
    "vix_ret",
    "dxy_ret",
]

# ---------------------------------------------------------------------------
# ITS settings
# ---------------------------------------------------------------------------
ITS_PRE_WINDOW = 60
ITS_POST_WINDOW = 30
