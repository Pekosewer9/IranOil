"""Diagnostic tests: Durbin-Watson, Breusch-Pagan, Newey-West comparison.

CRITICAL: DW is computed on the MAIN multi-event regression residuals,
NOT on a trivial 'brent_ret ~ const' model.

Usage
-----
    python src/06_diagnostics.py

Inputs:
    - data_processed/model_daily.csv
    - data_processed/event_table_final.csv

Outputs:
    - data_processed/diagnostics_results.csv
    - output/tables/table_06_diagnostics.xlsx
    - output/tables/table_07_newey_west_compare.xlsx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import (
    DATA_PROCESSED,
    DEFAULT_CONTROLS,
    EVENT_WINDOWS,
    HAC_LAGS,
    MAIN_RET_COL,
    MARKET_RET_COL,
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
# Durbin-Watson
# ---------------------------------------------------------------------------
def run_durbin_watson_test(residuals: np.ndarray | pd.Series) -> float:
    """Compute the Durbin-Watson statistic."""
    res = np.asarray(residuals, dtype=float)
    res = res[~np.isnan(res)]
    if len(res) < 2:
        return np.nan
    diff = np.diff(res)
    dw = float(np.sum(diff**2) / np.sum(res**2))
    return dw


def _dw_interpretation(dw: float) -> str:
    if pd.isna(dw):
        return "unknown"
    if 1.8 <= dw <= 2.2:
        return "no clear first-order autocorrelation"
    if dw < 1.8:
        return "possible positive autocorrelation"
    return "possible negative autocorrelation"


# ---------------------------------------------------------------------------
# Breusch-Pagan
# ---------------------------------------------------------------------------
def run_breusch_pagan_test(
    model_result: sm.regression.linear_model.RegressionResultsWrapper,
) -> dict:
    """Run Breusch-Pagan test for heteroskedasticity."""
    try:
        lm_stat, lm_pval, f_stat, f_pval = het_breuschpagan(
            model_result.resid, model_result.model.exog,
        )
        return {
            "lm_stat": float(lm_stat),
            "lm_pvalue": float(lm_pval),
            "f_stat": float(f_stat),
            "f_pvalue": float(f_pval),
        }
    except Exception as exc:
        log_step(f"[WARNING] Breusch-Pagan test failed: {exc}")
        return {
            "lm_stat": np.nan,
            "lm_pvalue": np.nan,
            "f_stat": np.nan,
            "f_pvalue": np.nan,
        }


# ---------------------------------------------------------------------------
# Build main multi-event regression (shared by DW, BP, NW compare)
# ---------------------------------------------------------------------------
def build_main_regression(
    model: pd.DataFrame,
    event_table: pd.DataFrame,
) -> dict | None:
    """Fit the main multi-event regression used in 05_its_regression.py.

    Returns a dict with keys:
        result, y, X, event_dummies, controls_used, n_obs, r_squared, adj_r_squared
    """
    verified = event_table[
        event_table.get("verification_status", pd.Series()) == "verified"
    ]
    if verified.empty and "verification_status" not in event_table.columns:
        verified = event_table
    if verified.empty:
        return None

    df = model.dropna(subset=[MAIN_RET_COL]).copy()

    # Event dummies for window [0,1]
    event_window_name = "0_1"
    dummy_cols = [
        c for c in df.columns
        if c.startswith("D_E") and c.endswith(f"_{event_window_name}")
    ]
    if not dummy_cols:
        log_step("[WARNING] No event dummies found. Run 03_build_event_table.py first.")
        dummy_cols = [
            c for c in df.columns
            if c.startswith("D_E") and c not in [c2 for c2 in df.columns
                if c2.startswith("D_E_")]
        ]

    # Build design matrix
    X_dict = {"const": np.ones(len(df))}

    for dc in dummy_cols:
        X_dict[dc] = df[dc].fillna(0).values

    # Lagged return
    lag_col = f"{MAIN_RET_COL}_lag1"
    if lag_col in df.columns:
        X_dict[lag_col] = df[lag_col].fillna(0).values

    # Controls — at minimum wti_ret
    controls_used = []
    for ctrl in DEFAULT_CONTROLS:
        if ctrl in df.columns and df[ctrl].notna().sum() > 10:
            X_dict[ctrl] = df[ctrl].fillna(0).values
            controls_used.append(ctrl)
        else:
            log_step(f"[INFO] Control '{ctrl}' skipped (unavailable).")

    X = pd.DataFrame(X_dict, index=df.index)
    y = df[MAIN_RET_COL]

    try:
        result = sm.OLS(y, X, missing="drop").fit()
    except Exception as exc:
        log_step(f"[ERROR] Main regression failed: {exc}")
        return None

    return {
        "result": result,
        "y": y,
        "X": X,
        "event_dummies": dummy_cols,
        "controls_used": controls_used,
        "n_obs": int(result.nobs),
        "r_squared": result.rsquared,
        "adj_r_squared": result.rsquared_adj,
    }


# ---------------------------------------------------------------------------
# Newey-West comparison table
# ---------------------------------------------------------------------------
def build_newey_west_compare(reg_info: dict) -> pd.DataFrame:
    """Build OLS-vs-HAC comparison from the main regression."""
    result = reg_info["result"]
    hac = result.get_robustcov_results(cov_type="HAC", maxlags=HAC_LAGS)

    compare = pd.DataFrame({
        "term": result.params.index,
        "coef": np.atleast_1d(result.params),
        "std_err_ols": np.atleast_1d(result.bse),
        "t_ols": np.atleast_1d(result.tvalues),
        "p_value_ols": np.atleast_1d(result.pvalues),
        "std_err_hac": np.atleast_1d(hac.bse),
        "t_hac": np.atleast_1d(hac.tvalues),
        "p_value_hac": np.atleast_1d(hac.pvalues),
    })
    compare["ols_significance"] = compare["p_value_ols"].apply(add_significance_stars)
    compare["hac_significance"] = compare["p_value_hac"].apply(add_significance_stars)
    compare["n_obs"] = reg_info["n_obs"]
    compare["r_squared"] = reg_info["r_squared"]
    return compare


def main() -> None:
    ensure_directories()

    model_path = DATA_PROCESSED / "model_daily.csv"
    events_path = DATA_PROCESSED / "event_table_final.csv"

    if not model_path.exists():
        log_step("[ERROR] model_daily.csv not found.")
        return
    if not events_path.exists():
        log_step("[ERROR] event_table_final.csv not found.")
        return

    model = read_csv_date(model_path, date_cols=["date"])
    events = read_csv_date(events_path,
                           date_cols=["event_date_raw", "event_date_trading"])

    # ── Build main multi-event regression ─────────────────────────────────
    log_step("Building main multi-event regression for diagnostics...")
    reg_info = build_main_regression(model, events)

    if reg_info is None:
        log_step("[ERROR] Cannot fit main regression. Aborting diagnostics.")
        return

    result = reg_info["result"]
    y = reg_info["y"]
    X = reg_info["X"]
    residuals = result.resid
    ds = model["data_source"].iloc[0] if "data_source" in model.columns else "unknown"

    # ── Durbin-Watson (on main regression residuals) ──────────────────────
    log_step("Running Durbin-Watson on main regression residuals...")
    dw = run_durbin_watson_test(residuals)
    log_step(f"DW = {dw:.4f} — {_dw_interpretation(dw)}")

    # ── Breusch-Pagan (on main regression) ────────────────────────────────
    log_step("Running Breusch-Pagan on main regression...")
    bp = run_breusch_pagan_test(result)
    het_detected = bool(bp.get("lm_pvalue", 1.0) < 0.05)
    log_step(f"BP LM = {bp['lm_stat']:.4f}, p = {bp['lm_pvalue']:.4f} "
             f"— {'Heteroskedasticity DETECTED' if het_detected else 'No heteroskedasticity detected'}")

    # ── Build diagnostics results table ───────────────────────────────────
    diag_rows = [{
        "model_name": "multi_event_regression_main",
        "dependent_variable": MAIN_RET_COL,
        "event_window_used": "0_1",
        "included_event_dummies": ", ".join(reg_info["event_dummies"]),
        "included_controls": ", ".join(reg_info["controls_used"]),
        "n_obs": reg_info["n_obs"],
        "r_squared": reg_info["r_squared"],
        "adj_r_squared": reg_info["adj_r_squared"],
        "durbin_watson": dw,
        "bp_lm_stat": bp["lm_stat"],
        "bp_lm_pvalue": bp["lm_pvalue"],
        "bp_f_stat": bp["f_stat"],
        "bp_f_pvalue": bp["f_pvalue"],
        "heteroskedasticity_detected": het_detected,
        "hac_lags": HAC_LAGS,
        "residual_source_model": "multi_event_regression_main",
        "sample_consistent_with_main_regression": True,
        "data_source": ds,
    }]

    diag_df = pd.DataFrame(diag_rows)
    save_csv(diag_df, DATA_PROCESSED / "diagnostics_results.csv")
    save_excel(diag_df, OUTPUT_TABLES / "table_06_diagnostics.xlsx")
    log_step("Diagnostics table saved (DW + BP from main regression residuals).")

    # ── Newey-West comparison ─────────────────────────────────────────────
    log_step("Building Newey-West comparison table...")
    nw_df = build_newey_west_compare(reg_info)
    save_excel(nw_df, OUTPUT_TABLES / "table_07_newey_west_compare.xlsx")
    log_step(f"NW comparison: {len(nw_df)} terms.")

    log_step("06_diagnostics.py finished.")


if __name__ == "__main__":
    main()
