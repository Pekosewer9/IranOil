"""Single-event ITS and multi-event pooled regression with HAC errors.

Usage
-----
    python src/05_its_regression.py

Inputs:
    - data_processed/model_daily.csv
    - data_processed/event_table_final.csv

Outputs:
    - data_processed/its_results.csv
    - data_processed/multi_event_regression_results.csv
    - output/tables/table_04_its_regression.xlsx
    - output/tables/table_05_multi_event_regression.xlsx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import (
    DATA_PROCESSED,
    DEFAULT_CONTROLS,
    HAC_LAGS,
    ITS_PRE_WINDOW,
    ITS_POST_WINDOW,
    MAIN_RET_COL,
    OUTPUT_TABLES,
)
from utils import (
    add_significance_stars,
    ensure_directories,
    log_step,
    read_csv_date,
    save_csv,
    save_excel,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _hac_results(
    result: sm.regression.linear_model.RegressionResultsWrapper,
    lags: int = HAC_LAGS,
) -> pd.DataFrame:
    """Return a DataFrame with OLS and HAC standard errors / p-values."""
    hac = result.get_robustcov_results(cov_type="HAC", maxlags=lags)
    # bse/tvalues/pvalues may be numpy arrays or pandas Series
    _bse_hac = np.atleast_1d(hac.bse)
    _t_hac = np.atleast_1d(hac.tvalues)
    _p_hac = np.atleast_1d(hac.pvalues)
    out = pd.DataFrame({
        "term": result.params.index,
        "coef": np.atleast_1d(result.params),
        "std_err_ols": np.atleast_1d(result.bse),
        "t_ols": np.atleast_1d(result.tvalues),
        "p_value_ols": np.atleast_1d(result.pvalues),
        "std_err_hac": _bse_hac,
        "t_hac": _t_hac,
        "p_value_hac": _p_hac,
    })
    out["n_obs"] = int(result.nobs)
    out["r_squared"] = result.rsquared
    out["adj_r_squared"] = result.rsquared_adj
    return out


# ---------------------------------------------------------------------------
# Single-event ITS
# ---------------------------------------------------------------------------
def run_single_event_its(
    df: pd.DataFrame,
    event_row: pd.Series,
    ret_col: str = MAIN_RET_COL,
    pre_window: int = ITS_PRE_WINDOW,
    post_window: int = ITS_POST_WINDOW,
    hac_lags: int = HAC_LAGS,
) -> pd.DataFrame | None:
    """Fit an ITS model for a single event.

    Model: R_t = α + β1·Time_t + β2·Post_t + β3·PostTime_t + ε_t
    """
    t0 = event_row.get("event_trading_index")
    if pd.isna(t0):
        return None
    t0 = int(t0)

    start = t0 - pre_window
    end = t0 + post_window
    mask = (df["trading_index"] >= start) & (df["trading_index"] <= end)
    sub = df.loc[mask].copy()
    sub = sub.dropna(subset=[ret_col])

    if len(sub) < 20:
        return None

    sub["Time"] = sub["trading_index"] - t0
    sub["Post"] = (sub["trading_index"] >= t0).astype(int)
    sub["PostTime"] = sub["Post"] * sub["Time"]

    y = sub[ret_col]
    X = sm.add_constant(sub[["Time", "Post", "PostTime"]])

    try:
        result = sm.OLS(y, X, missing="drop").fit()
    except Exception:
        return None

    out = _hac_results(result, lags=hac_lags)
    out["event_id"] = event_row.get("event_id", "")
    return out


def run_all_its(
    model: pd.DataFrame,
    events: pd.DataFrame,
    ret_col: str = MAIN_RET_COL,
) -> pd.DataFrame:
    """Run ITS for every verified event."""
    verified = events[events.get("verification_status", pd.Series()) == "verified"]
    if verified.empty and "verification_status" not in events.columns:
        verified = events  # fallback if column missing

    parts = []
    for _, ev in verified.iterrows():
        its_df = run_single_event_its(model, ev, ret_col=ret_col)
        if its_df is not None:
            parts.append(its_df)
            log_step(f"ITS fitted for {ev.get('event_id', '?')} "
                     f"(n={its_df['n_obs'].iloc[0]})")

    if not parts:
        log_step("[INFO] No ITS results produced.")
        return pd.DataFrame()

    results = pd.concat(parts, ignore_index=True)
    return results


# ---------------------------------------------------------------------------
# Multi-event regression
# ---------------------------------------------------------------------------
def run_multi_event_regression(
    df: pd.DataFrame,
    event_table: pd.DataFrame,
    ret_col: str = MAIN_RET_COL,
    event_window_name: str = "0_1",
    controls: list[str] | None = None,
    hac_lags: int = HAC_LAGS,
) -> pd.DataFrame:
    """Pooled multi-event regression.

    Model: R_t = α + Σγ_k·D_k,t + φ·R_{t-1} + θ·X_t + ε_t
    """
    if controls is None:
        controls = list(DEFAULT_CONTROLS)

    df = df.dropna(subset=[ret_col])

    # Collect event dummy columns for the chosen window
    dummy_cols = [
        c for c in df.columns
        if c.startswith("D_E") and c.endswith(f"_{event_window_name}")
    ]
    if not dummy_cols:
        log_step(f"[WARNING] No event dummies found for window '{event_window_name}'. "
                 f"Run 03_build_event_table.py first.")
        # Fallback: try without window suffix
        dummy_cols = [c for c in df.columns if c.startswith("D_E") and "_" not in c[3:]]

    log_step(f"Multi-event regression: {len(dummy_cols)} event dummies, "
             f"window = {event_window_name}")

    # Build X DataFrame with explicit index
    X_dict = {"const": np.ones(len(df))}

    # Event dummies
    for dc in dummy_cols:
        X_dict[dc] = df[dc].fillna(0).values

    # Lagged return
    lag_col = f"{ret_col}_lag1"
    if lag_col in df.columns:
        X_dict[lag_col] = df[lag_col].fillna(0).values

    # Control variables
    available_controls = []
    for ctrl in controls:
        if ctrl in df.columns and df[ctrl].notna().sum() > 10:
            X_dict[ctrl] = df[ctrl].fillna(0).values
            available_controls.append(ctrl)
        else:
            log_step(f"[INFO] Control '{ctrl}' unavailable or mostly missing — skipped.")

    X = pd.DataFrame(X_dict, index=df.index)
    y_clean = df[ret_col]

    try:
        result = sm.OLS(y_clean, X, missing="drop").fit()
    except Exception as exc:
        log_step(f"[ERROR] Multi-event regression failed: {exc}")
        return pd.DataFrame()

    out = _hac_results(result, lags=hac_lags)
    return out


def main() -> None:
    ensure_directories()

    # --- Load data ---------------------------------------------------------
    model_path = DATA_PROCESSED / "model_daily.csv"
    events_path = DATA_PROCESSED / "event_table_final.csv"

    if not model_path.exists() or not events_path.exists():
        log_step("[ERROR] Required input files missing. Run earlier steps first.")
        return

    model = read_csv_date(model_path, date_cols=["date"])
    events = read_csv_date(events_path, date_cols=["event_date_raw", "event_date_trading"])

    verified = events[events.get("verification_status", pd.Series()) == "verified"]
    if verified.empty and "verification_status" not in events.columns:
        verified = events
    if verified.empty:
        log_step("[INFO] No verified events. Skipping regressions.")
        return

    # --- Single-event ITS --------------------------------------------------
    log_step("Running single-event ITS regressions...")
    its_results = run_all_its(model, verified, ret_col=MAIN_RET_COL)
    if not its_results.empty:
        save_csv(its_results, DATA_PROCESSED / "its_results.csv")
        save_excel(its_results, OUTPUT_TABLES / "table_04_its_regression.xlsx")
        n_sig = (its_results["p_value_hac"] < 0.05).sum()
        log_step(f"ITS: {n_sig} significant Post coefficients (HAC p<0.05).")

    # --- Multi-event regression --------------------------------------------
    log_step("Running multi-event pooled regression...")
    multi_results = run_multi_event_regression(
        model, verified, ret_col=MAIN_RET_COL, event_window_name="0_1",
    )
    if not multi_results.empty:
        save_csv(multi_results, DATA_PROCESSED / "multi_event_regression_results.csv")
        save_excel(multi_results, OUTPUT_TABLES / "table_05_multi_event_regression.xlsx")
        log_step(f"Multi-event regression: R² = {multi_results['r_squared'].iloc[0]:.4f}")

    log_step("05_its_regression.py finished.")


if __name__ == "__main__":
    main()
