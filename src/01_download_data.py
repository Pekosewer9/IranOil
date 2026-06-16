"""Download raw data: EIA XLS priority, then fallback to FRED/Yahoo.

Usage
-----
    python src/01_download_data.py

Priority:
    1. Local EIA XLS files (RBRTEd.xls, RWTCd.xls) → run 00_prepare_eia_data
    2. Existing fred_wti_brent.csv → skip download
    3. FRED online download → attempt if network available
    4. Fail if no real data available (no synthetic data in formal mode)

All output is written to data_raw/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import DATA_RAW, END_DATE, START_DATE
from utils import ensure_directories, log_step, save_csv

# ---------------------------------------------------------------------------
# FRED series IDs
# ---------------------------------------------------------------------------
FRED_SERIES = {
    "wti_price": "DCOILWTICO",
    "brent_price": "DCOILBRENTEU",
}

YAHOO_TICKER = "CL=F"

CONTROL_SERIES = {
    "sp500": "SP500",
    "vix": "VIXCLS",
    "dxy": "DTWEXBGS",
}


def _eia_xls_available() -> bool:
    return (
        (DATA_RAW / "RBRTEd.xls").exists()
        and (DATA_RAW / "RWTCd.xls").exists()
    )


def _csv_available() -> bool:
    return (DATA_RAW / "fred_wti_brent.csv").exists()


def _download_fred(series_map: dict[str, str]) -> pd.DataFrame:
    """Download one or more FRED series."""
    try:
        import pandas_datareader.data as web
    except ImportError:
        log_step("[WARNING] pandas_datareader not installed. Cannot download FRED.")
        return pd.DataFrame()

    dfs = []
    for col_name, series_id in series_map.items():
        try:
            s = web.DataReader(series_id, "fred", start=START_DATE, end=END_DATE)
            s = s.rename(columns={s.columns[0]: col_name})
            dfs.append(s)
            log_step(f"[INFO] Downloaded FRED {series_id} → {col_name}, rows = {len(s)}")
        except Exception as exc:
            log_step(f"[WARNING] FRED download failed for {series_id}: {exc}")

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, axis=1).reset_index()
    df = df.rename(columns={"index": "date", "DATE": "date"})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _download_yahoo() -> pd.DataFrame | None:
    """Download CL=F futures from Yahoo Finance."""
    try:
        import yfinance as yf
    except ImportError:
        return None

    try:
        ticker = yf.download(YAHOO_TICKER, start=START_DATE, end=END_DATE,
                             auto_adjust=True, progress=False)
        if ticker.empty:
            raise ValueError("Empty download")
        if isinstance(ticker.columns, pd.MultiIndex):
            ticker.columns = ticker.columns.get_level_values(0)
        ticker = ticker.reset_index()
        col_map = {
            "Date": "date", "Open": "cl_open", "High": "cl_high",
            "Low": "cl_low", "Close": "cl_close",
            "Adj Close": "cl_adj_close", "Volume": "cl_volume",
        }
        ticker = ticker.rename(columns=col_map)
        ticker["date"] = pd.to_datetime(ticker["date"])
        log_step(f"[INFO] Downloaded Yahoo CL=F, rows = {len(ticker)}")
        return ticker
    except Exception as exc:
        log_step(f"[WARNING] Yahoo CL=F download failed: {exc}")
        return None


def _download_controls() -> pd.DataFrame:
    """Download S&P 500, VIX, DXY from FRED."""
    try:
        import pandas_datareader.data as web
    except ImportError:
        return pd.DataFrame()

    dfs = []
    for col_name, series_id in CONTROL_SERIES.items():
        try:
            s = web.DataReader(series_id, "fred", start=START_DATE, end=END_DATE)
            s = s.rename(columns={s.columns[0]: col_name})
            dfs.append(s)
        except Exception as exc:
            log_step(f"[WARNING] Control download failed for {series_id}: {exc}")

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, axis=1).reset_index()
    df = df.rename(columns={"index": "date", "DATE": "date"})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    for col in ["vix", "dxy"]:
        if col in df.columns:
            df[col] = df[col].ffill()
    return df


def main(allow_synthetic: bool = False) -> None:
    """Run the data acquisition step.

    Parameters
    ----------
    allow_synthetic : bool
        If True, generate synthetic test data when no real data is available.
        Synthetic data goes to output/test/ not output/.
    """
    ensure_directories()

    # --- Priority 1: EIA XLS files -------------------------------------------
    if _eia_xls_available():
        log_step("[INFO] EIA XLS files found. Run 00_prepare_eia_data.py first, or:")
        log_step("       python src/run_all.py --skip-download  (if CSV already exists)")
        if not _csv_available():
            log_step("[INFO] fred_wti_brent.csv not found. Please run 00_prepare_eia_data.py")
            log_step("       or: python src/run_all.py  (without --skip-download)")
        return

    # --- Priority 2: Existing CSV --------------------------------------------
    if _csv_available():
        log_step("[INFO] fred_wti_brent.csv already exists. Skipping download.")
        log_step("       To re-download, delete the CSV first.")
        df = pd.read_csv(DATA_RAW / "fred_wti_brent.csv", parse_dates=["date"])
        log_step(f"       Existing CSV: {len(df)} rows, "
                 f"{df['date'].min().date()} → {df['date'].max().date()}")
        return

    # --- Priority 3: FRED online ---------------------------------------------
    log_step("[INFO] No local data found. Trying FRED online download...")
    fred_df = _download_fred(FRED_SERIES)
    fred_path = DATA_RAW / "fred_wti_brent.csv"

    if not fred_df.empty:
        fred_df["data_source"] = "fred_online"
        save_csv(fred_df, fred_path)
        log_step(f"[INFO] Saved FRED data: {len(fred_df)} rows")
    else:
        # --- Priority 4: Synthetic (only if explicitly allowed) ---------------
        if allow_synthetic:
            log_step("[WARNING] All real data sources failed. Generating synthetic test data.")
            log_step("[WARNING] SYNTHETIC DATA — NOT FOR RESEARCH USE.")
            _generate_synthetic()
        else:
            log_step("[ERROR] Cannot obtain real oil price data.")
            log_step("  Options:")
            log_step("  1. Place EIA XLS files in data_raw/RBRTEd.xls and data_raw/RWTCd.xls")
            log_step("  2. Place a pre-downloaded CSV at data_raw/fred_wti_brent.csv")
            log_step("  3. Ensure network access to fred.stlouisfed.org")
            log_step("  4. Run with --allow-synthetic-test for test data only")
            raise RuntimeError("No real oil price data available.")

    # --- Optional: Yahoo CL=F ------------------------------------------------
    log_step("[INFO] Trying Yahoo CL=F download (optional)...")
    yahoo_df = _download_yahoo()
    if yahoo_df is not None:
        save_csv(yahoo_df, DATA_RAW / "yahoo_cl_f.csv")

    # --- Optional: Controls --------------------------------------------------
    log_step("[INFO] Trying control variable download (optional)...")
    controls_df = _download_controls()
    if not controls_df.empty:
        save_csv(controls_df, DATA_RAW / "controls_raw.csv")
    else:
        log_step("[WARNING] No control variables downloaded.")

    log_step("01_download_data.py finished.")


def _generate_synthetic() -> None:
    """Generate synthetic test data (for testing only)."""
    import numpy as np

    np.random.seed(42)
    dates = pd.bdate_range("2025-01-01", "2026-06-12")
    n = len(dates)

    wti = np.zeros(n)
    brent = np.zeros(n)
    wti[0] = 70.0
    brent[0] = 75.0

    for i in range(1, n):
        wti_ret = np.random.normal(0, 0.02)
        brent_ret = np.random.normal(0, 0.018) + (wti_ret * 0.7)
        wti[i] = wti[i - 1] * np.exp(wti_ret)
        brent[i] = brent[i - 1] * np.exp(brent_ret)

    df = pd.DataFrame({
        "date": dates,
        "wti_price": wti.round(2),
        "brent_price": brent.round(2),
        "data_source": "synthetic_test",
    })
    save_csv(df, DATA_RAW / "fred_wti_brent.csv")
    log_step("[WARNING] Synthetic test data saved. NOT FOR RESEARCH USE.")


if __name__ == "__main__":
    main()
