"""Prepare EIA official XLS files into the standard fred_wti_brent.csv.

Reads:
    data_raw/RBRTEd.xls  -- Europe Brent Spot Price FOB (daily)
    data_raw/RWTCd.xls   -- Cushing, OK WTI Spot Price FOB (daily)

Produces:
    data_raw/fred_wti_brent.csv  (columns: date, wti_price, brent_price, data_source)

Supports:
    - Windows with Excel installed (via pywin32 COM)
    - Cross-platform with xlrd (optional)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import DATA_RAW, START_DATE
from utils import ensure_directories, log_step, save_csv


def _read_xls_com(filepath: Path) -> pd.DataFrame:
    """Read an old-format .xls file using Excel COM (Windows only).

    Reads the entire UsedRange as a block for performance.
    """
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    try:
        excel = win32com.client.Dispatch("Excel.Application")
        excel.Visible = False
        excel.DisplayAlerts = False
        excel.EnableEvents = False
        excel.ScreenUpdating = False

        abs_path = str(filepath.resolve())
        wb = excel.Workbooks.Open(abs_path, ReadOnly=True)

        # Find data sheet (skip "Contents")
        data_sheet = wb.Sheets(1)  # default
        for i in range(1, wb.Sheets.Count + 1):
            if wb.Sheets(i).Name != "Contents":
                data_sheet = wb.Sheets(i)
                break

        # Read entire UsedRange as a block (single COM call)
        used = data_sheet.UsedRange
        raw_data = used.Value  # returns tuple of tuples

        wb.Close(False)
        excel.Quit()

        # Convert to DataFrame
        if raw_data is None:
            raise ValueError(f"No data in {filepath.name}")

        df = pd.DataFrame(list(raw_data))

        # Find header row (contains "Date")
        header_idx = None
        for i in range(min(20, len(df))):
            row_str = " ".join(
                str(v) for v in df.iloc[i].tolist() if v is not None
            )
            if "date" in row_str.lower():
                header_idx = i
                break

        if header_idx is None:
            raise ValueError(
                f"Could not find 'Date' header in {filepath.name}. "
                f"First rows: {df.head(5).to_string()}"
            )

        # Set header and remove metadata rows
        df.columns = [str(c) if c is not None else f"col_{j}"
                      for j, c in enumerate(df.iloc[header_idx])]
        df = df.iloc[header_idx + 1:].reset_index(drop=True)

        # Identify date and price columns
        date_col = None
        price_col = None
        for c in df.columns:
            cs = str(c).strip().lower()
            if "date" in cs:
                date_col = c
            elif any(kw in cs for kw in ["price", "dollar", "wti", "brent", "spot"]):
                price_col = c

        if date_col is None or price_col is None:
            raise ValueError(
                f"Could not identify columns in {filepath.name}. "
                f"Columns: {df.columns.tolist()}"
            )

        df = df[[date_col, price_col]].copy()
        df.columns = ["date", "price"]

        return df

    finally:
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass


def _read_xls_xlrd(filepath: Path) -> pd.DataFrame:
    """Read an old-format .xls file using xlrd (cross-platform fallback)."""
    import xlrd

    wb = xlrd.open_workbook(str(filepath))
    # Find data sheet
    sheet_names = wb.sheet_names()
    data_sheet_name = "Data 1"
    if data_sheet_name not in sheet_names:
        for sn in sheet_names:
            if sn != "Contents":
                data_sheet_name = sn
                break

    sh = wb.sheet_by_name(data_sheet_name)

    # Find header row
    header_idx = None
    for r in range(min(10, sh.nrows)):
        row_vals = [str(sh.cell_value(r, c)) for c in range(sh.ncols)]
        if any("date" in v.lower() for v in row_vals):
            header_idx = r
            break

    if header_idx is None:
        header_idx = 2  # default for EIA format

    # Read data from header row onward
    headers = [str(sh.cell_value(header_idx, c)) for c in range(sh.ncols)]
    data = []
    for r in range(header_idx + 1, sh.nrows):
        row = [sh.cell_value(r, c) for c in range(sh.ncols)]
        data.append(row)

    df = pd.DataFrame(data, columns=headers)

    # Rename columns
    date_col = None
    price_col = None
    for c in df.columns:
        cs = str(c).strip().lower()
        if "date" in cs:
            date_col = c
        elif any(kw in cs for kw in ["price", "dollar", "wti", "brent", "spot"]):
            price_col = c

    df = df[[date_col, price_col]].copy()
    df.columns = ["date", "price"]
    return df


def read_eia_xls(filepath: Path) -> pd.DataFrame:
    """Read an EIA .xls file, auto-detecting the available reader.

    Returns DataFrame with columns ['date', 'price'].
    """
    # Try COM first (Windows with Excel), then xlrd
    try:
        import win32com.client  # noqa: F401
        log_step(f"Reading {filepath.name} via Excel COM...")
        return _read_xls_com(filepath)
    except (ImportError, Exception) as com_exc:
        log_step(f"COM read failed ({com_exc}), trying xlrd...")

    try:
        import xlrd  # noqa: F401
        log_step(f"Reading {filepath.name} via xlrd...")
        return _read_xls_xlrd(filepath)
    except ImportError:
        raise RuntimeError(
            "Cannot read .xls files. Install one of:\n"
            "  pip install pywin32    (Windows, requires Excel)\n"
            "  pip install xlrd       (cross-platform)\n"
            "Or convert files to CSV manually and place as:\n"
            f"  {DATA_RAW / 'fred_wti_brent.csv'}"
        )


def _to_naive_datetime(series: pd.Series) -> pd.Series:
    """Convert a datetime series to tz-naive, handling various input types.

    The COM bridge returns tz-aware pywintypes.datetime objects.
    We convert through string → date-only to strip all timezone info.
    """
    # Convert each element to date-only string, then parse
    def _clean(v):
        try:
            if hasattr(v, "strftime"):
                return v.strftime("%Y-%m-%d")
            s = str(v)
            # Take only the date part (first 10 chars for ISO format)
            if len(s) >= 10:
                return s[:10]
            return s
        except Exception:
            return None

    cleaned = series.apply(_clean)
    result = pd.to_datetime(cleaned, errors="coerce")
    return result


def process_eia_files() -> pd.DataFrame:
    """Process both EIA XLS files and return merged DataFrame."""
    brent_path = DATA_RAW / "RBRTEd.xls"
    wti_path = DATA_RAW / "RWTCd.xls"

    missing = []
    for p, label in [(brent_path, "Brent"), (wti_path, "WTI")]:
        if not p.exists():
            missing.append(f"  {p} ({label})")

    if missing:
        raise FileNotFoundError(
            "EIA XLS files not found:\n" + "\n".join(missing) +
            "\n\nPlease place the files in data_raw/ and re-run."
        )

    # Read Brent
    brent_df = read_eia_xls(brent_path)
    n_brent_raw = len(brent_df)
    brent_df["date"] = _to_naive_datetime(brent_df["date"])
    brent_df["price"] = pd.to_numeric(brent_df["price"], errors="coerce")
    brent_df = brent_df.dropna(subset=["date", "price"])
    brent_df = brent_df.rename(columns={"price": "brent_price"})
    log_step(f"Brent raw rows: {n_brent_raw}, after cleaning: {len(brent_df)}")

    # Read WTI
    wti_df = read_eia_xls(wti_path)
    n_wti_raw = len(wti_df)
    wti_df["date"] = _to_naive_datetime(wti_df["date"])
    wti_df["price"] = pd.to_numeric(wti_df["price"], errors="coerce")
    wti_df = wti_df.dropna(subset=["date", "price"])
    wti_df = wti_df.rename(columns={"price": "wti_price"})
    log_step(f"WTI raw rows: {n_wti_raw}, after cleaning: {len(wti_df)}")

    # Filter to START_DATE and beyond
    start_dt = pd.Timestamp(START_DATE)
    brent_df = brent_df[brent_df["date"] >= start_dt]
    wti_df = wti_df[wti_df["date"] >= start_dt]

    # Deduplicate by date (keep last)
    brent_df = brent_df.drop_duplicates(subset="date", keep="last")
    wti_df = wti_df.drop_duplicates(subset="date", keep="last")

    # Merge
    merged = pd.merge(wti_df, brent_df, on="date", how="outer")
    merged = merged.sort_values("date").reset_index(drop=True)

    # Add data source marker
    merged["data_source"] = "eia_real"

    # Report
    wti_count = merged["wti_price"].notna().sum()
    brent_count = merged["brent_price"].notna().sum()
    missing_wti = merged["wti_price"].isna().sum()
    missing_brent = merged["brent_price"].isna().sum()

    log_step(f"Merged rows: {len(merged)}")
    log_step(f"Date range: {merged['date'].min().date()} → {merged['date'].max().date()}")
    log_step(f"WTI non-null: {wti_count}, missing: {missing_wti}")
    log_step(f"Brent non-null: {brent_count}, missing: {missing_brent}")

    return merged


def main() -> None:
    ensure_directories()

    log_step("Processing EIA official XLS files...")
    df = process_eia_files()

    output_path = DATA_RAW / "fred_wti_brent.csv"
    save_csv(df, output_path)
    log_step(f"Output: {output_path}")
    log_step("00_prepare_eia_data.py finished.")


if __name__ == "__main__":
    main()
