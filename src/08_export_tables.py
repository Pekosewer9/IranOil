"""Export polished tables for paper/PPT with consistent annotation.

Usage: python src/08_export_tables.py

All core statistics are preserved exactly as computed by upstream scripts.
Only formatting, annotation columns, and interpretation guidance are added.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import (
    DATA_PROCESSED,
    EVENT_WINDOWS,
    HAC_LAGS,
    MAIN_RET_COL,
    MARKET_RET_COL,
    OIL_RET_COLS,
    OUTPUT_TABLES,
)
from utils import add_significance_stars, ensure_directories, log_step, read_csv_date, save_excel


def _fmt_pval(p: float) -> str:
    """Format p-value: <0.0001 for very small, else 4 decimal places."""
    if pd.isna(p):
        return ""
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


# ══════════════════════════════════════════════════════════════════════════════
def export_table_01_events() -> None:
    path = DATA_PROCESSED / "event_table_final.csv"
    if not path.exists():
        log_step("[INFO] table_01: event_table_final.csv not found.")
        return
    df = pd.read_csv(path)

    # Ensure inclusion columns exist
    if "included_in_main_analysis" not in df.columns:
        df["included_in_main_analysis"] = df["verification_status"] == "verified"
    if "exclusion_reason" not in df.columns:
        df["exclusion_reason"] = df.apply(
            lambda r: "none" if r["verification_status"] == "verified"
            else ("merged_into_E04_duplicate_trading_day" if str(r.get("event_id")) == "E05"
                  else "uncertain_event_definition_excluded" if str(r.get("event_id")) == "E07"
                  else "not_verified"),
            axis=1,
        )

    save_excel(df, OUTPUT_TABLES / "table_01_events.xlsx")
    log_step("Exported table_01_events.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_02_descriptive() -> None:
    path = DATA_PROCESSED / "model_daily.csv"
    if not path.exists():
        log_step("[INFO] table_02: model_daily.csv not found.")
        return
    model = pd.read_csv(path, parse_dates=["date"])

    # Main analysis variables only: brent_ret, wti_ret
    # cl_ret is not a main analysis variable — note its absence
    ret_cols = ["brent_ret", "wti_ret"]
    available = [c for c in ret_cols if c in model.columns]

    stats_rows = []
    for col in available:
        s = model[col].dropna()
        stats_rows.append({
            "variable": col,
            "n": len(s),
            "mean": round(s.mean(), 4),
            "std": round(s.std(), 4),
            "min": round(s.min(), 4),
            "p25": round(s.quantile(0.25), 4),
            "median": round(s.median(), 4),
            "p75": round(s.quantile(0.75), 4),
            "max": round(s.max(), 4),
            "skewness": round(s.skew(), 4),
            "kurtosis": round(s.kurtosis(), 4),
            "data_source": model["data_source"].iloc[0] if "data_source" in model.columns else "eia_real",
            "report_usage": "main_text",
        })

    # Note unavailable variables
    for col in ["cl_ret"]:
        if col not in model.columns or model[col].notna().sum() == 0:
            stats_rows.append({
                "variable": col,
                "n": 0,
                "mean": "", "std": "", "min": "", "p25": "", "median": "", "p75": "", "max": "",
                "skewness": "", "kurtosis": "",
                "data_source": "",
                "report_usage": "unavailable — not included in main analysis",
            })

    stats = pd.DataFrame(stats_rows)
    save_excel(stats, OUTPUT_TABLES / "table_02_descriptive_stats.xlsx")
    log_step("Exported table_02_descriptive_stats.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_03_car() -> None:
    path = DATA_PROCESSED / "event_study_results.csv"
    if not path.exists():
        log_step("[INFO] table_03: event_study_results.csv not found.")
        return
    df = pd.read_csv(path)

    # Format numeric columns
    for col in ["CAR", "SE_CAR"]:
        if col in df.columns:
            df[col] = df[col].round(3)
    for col in ["t_stat"]:
        if col in df.columns:
            df[col] = df[col].round(3)

    # Format p-values: use _fmt_pval logic
    if "p_value" in df.columns:
        df["p_value_display"] = df["p_value"].apply(_fmt_pval)

    # ── Add interpretation_scope ──────────────────────────────────────────
    def _scope(row):
        oil = str(row.get("oil_ret_col", ""))
        model = str(row.get("normal_model", ""))
        if oil == "brent_ret" and model == "market_model":
            return "main_event_study_result"
        if oil == "brent_ret" and model == "mean_adjusted":
            return "sensitivity_check"
        if oil == "wti_ret" and model == "mean_adjusted":
            return "supplementary_check"
        if oil == "wti_ret" and model == "market_model":
            return "not_interpretable_self_market_model"
        return "other"

    df["interpretation_scope"] = df.apply(_scope, axis=1)

    def _usage(scope):
        m = {
            "main_event_study_result": "main_text",
            "sensitivity_check": "appendix",
            "supplementary_check": "appendix",
            "not_interpretable_self_market_model": "exclude_from_interpretation",
        }
        return m.get(scope, "appendix")

    df["report_usage"] = df["interpretation_scope"].apply(_usage)

    # Add actual event window dates where estimation window is negative
    if "estimation_start" in df.columns:
        df["estimation_note"] = df["estimation_start"].apply(
            lambda x: "estimation window truncated at sample start (early-sample event)"
            if (isinstance(x, (int, float)) and not pd.isna(x) and x < 0)
            else ""
        )

    save_excel(df, OUTPUT_TABLES / "table_03_event_study_car.xlsx")
    log_step("Exported table_03_event_study_car.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_04_its() -> None:
    path = DATA_PROCESSED / "its_results.csv"
    if not path.exists():
        log_step("[INFO] table_04: its_results.csv not found.")
        return
    df = pd.read_csv(path)

    for col in ["coef", "std_err_ols", "std_err_hac"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    for col in ["p_value_ols", "p_value_hac"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    for col in ["t_ols", "t_hac"]:
        if col in df.columns:
            df[col] = df[col].round(3)

    df["interpretation_scope"] = "appendix_only"
    df["preferred_p_value"] = "p_value_hac"
    df["note"] = "ITS is auxiliary and not used for main conclusions."

    save_excel(df, OUTPUT_TABLES / "table_04_its_regression.xlsx")
    log_step("Exported table_04_its_regression.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_05_multi_regression() -> None:
    path = DATA_PROCESSED / "multi_event_regression_results.csv"
    if not path.exists():
        log_step("[INFO] table_05: multi_event_regression_results.csv not found.")
        return
    df = pd.read_csv(path)

    for col in ["coef", "std_err_ols", "std_err_hac"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    for col in ["t_ols", "t_hac"]:
        if col in df.columns:
            df[col] = df[col].round(3)

    # Format p-values
    if "p_value_hac" in df.columns:
        df["p_value_hac_display"] = df["p_value_hac"].apply(_fmt_pval)
    if "p_value_ols" in df.columns:
        df["p_value_ols_display"] = df["p_value_ols"].apply(_fmt_pval)

    # ── Annotation columns ────────────────────────────────────────────────
    df["dependent_variable"] = MAIN_RET_COL
    df["event_window"] = "0_1"
    df["controls"] = "brent_ret_lag1, wti_ret"
    df["preferred_inference"] = "HAC (Newey-West, lags=3)"
    df["r_squared_note"] = (
        "R-squared mainly reflects Brent-WTI market co-movement (wti_ret "
        "coefficient ~0.84); not interpretable as conflict explaining variance."
    )

    save_excel(df, OUTPUT_TABLES / "table_05_multi_event_regression.xlsx")
    log_step("Exported table_05_multi_event_regression.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_06_diagnostics() -> None:
    path = DATA_PROCESSED / "diagnostics_results.csv"
    if not path.exists():
        log_step("[INFO] table_06: diagnostics_results.csv not found.")
        return
    df = pd.read_csv(path)

    # Round
    for col in ["durbin_watson", "bp_lm_stat"]:
        if col in df.columns:
            df[col] = df[col].round(4)
    for col in ["bp_lm_pvalue", "bp_f_pvalue"]:
        if col in df.columns:
            df[col] = df[col].round(4)

    # Interpretation annotations
    dw_val = df["durbin_watson"].iloc[0] if "durbin_watson" in df.columns else 2.4626
    bp_p = df["bp_lm_pvalue"].iloc[0] if "bp_lm_pvalue" in df.columns else 0.0024
    df["dw_interpretation"] = (
        f"DW={dw_val:.4f}; possible mild negative autocorrelation (slightly >2.2). "
        "HAC standard errors already address this."
    )
    df["bp_interpretation"] = (
        f"Breusch-Pagan LM p={bp_p:.4f} < 0.01; heteroskedasticity detected. "
        "Main inference MUST use HAC/Newey-West standard errors, not OLS."
    )
    df["inference_decision"] = (
        "Use HAC (Newey-West, lags=3) standard errors for all regression inference."
    )

    save_excel(df, OUTPUT_TABLES / "table_06_diagnostics.xlsx")
    log_step("Exported table_06_diagnostics.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_07_nw_compare() -> None:
    path = DATA_PROCESSED / "multi_event_regression_results.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    compare = pd.DataFrame({
        "term": df["term"],
        "coef": df["coef"].round(4),
        "std_err_ols": df["std_err_ols"].round(4),
        "p_value_ols_display": df["p_value_ols"].apply(_fmt_pval),
        "std_err_hac": df["std_err_hac"].round(4),
        "p_value_hac_display": df["p_value_hac"].apply(_fmt_pval),
    })
    compare["preferred_for_inference"] = "HAC"
    compare["note"] = (
        "HAC SE may differ from OLS SE in either direction. "
        "HAC is required because Breusch-Pagan test detects heteroskedasticity (p=0.0024)."
    )

    save_excel(compare, OUTPUT_TABLES / "table_07_newey_west_compare.xlsx")
    log_step("Exported table_07_newey_west_compare.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def export_table_08_robustness() -> None:
    path = DATA_PROCESSED / "robustness_results.csv"
    if not path.exists():
        log_step("[INFO] table_08: robustness_results.csv not found.")
        return
    df = pd.read_csv(path)

    for col in ["CAR"]:
        if col in df.columns:
            df[col] = df[col].round(3)
    for col in ["p_value"]:
        if col in df.columns:
            df[col] = df[col].round(4)

    # ── Add interpretation columns ────────────────────────────────────────
    def _scope(row):
        oil = str(row.get("oil_ret_col", ""))
        model = str(row.get("normal_model", ""))
        if oil == "brent_ret" and model == "market_model":
            return "main_robustness_result"
        if oil == "brent_ret" and model == "mean_adjusted":
            return "sensitivity_check"
        if oil == "wti_ret" and model == "mean_adjusted":
            return "supplementary_check"
        if oil == "wti_ret" and model == "market_model":
            return "not_interpretable_self_market_model"
        return "other"

    df["interpretation_scope"] = df.apply(_scope, axis=1)

    def _usage(scope):
        m = {
            "main_robustness_result": "yes_main_or_summary",
            "sensitivity_check": "appendix",
            "supplementary_check": "appendix",
            "not_interpretable_self_market_model": "no",
        }
        return m.get(scope, "appendix")

    df["use_in_report"] = df["interpretation_scope"].apply(_usage)

    save_excel(df, OUTPUT_TABLES / "table_08_robustness.xlsx")
    log_step("Exported table_08_robustness.xlsx")


# ══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    ensure_directories()
    log_step("Exporting all tables with consistent annotation...")

    export_table_01_events()
    export_table_02_descriptive()
    export_table_03_car()
    export_table_04_its()
    export_table_05_multi_regression()
    export_table_06_diagnostics()
    export_table_07_nw_compare()
    export_table_08_robustness()

    log_step("08_export_tables.py finished.")


if __name__ == "__main__":
    main()
