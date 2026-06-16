"""Event study: fit normal-return models, compute AR / CAR / t / p.

Usage
-----
    python src/04_event_study.py

Inputs:
    - data_processed/model_daily.csv
    - data_processed/event_table_final.csv

Outputs:
    - data_processed/event_study_results.csv
    - output/tables/table_03_event_study_car.xlsx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import (
    DATA_PROCESSED,
    ESTIMATION_WINDOW,
    EVENT_WINDOWS,
    MAIN_RET_COL,
    MARKET_RET_COL,
    MIN_ESTIMATION_OBS,
    OIL_RET_COLS,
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
# Normal-return model fitting
# ---------------------------------------------------------------------------
def fit_normal_return_model(
    estimation_df: pd.DataFrame,
    oil_ret_col: str,
    market_ret_col: str | None,
    model_type: str,
) -> dict | None:
    """Fit a normal-return model on *estimation_df*.

    Parameters
    ----------
    model_type : {"market_model", "mean_adjusted"}

    Returns
    -------
    dict with keys: model_type, alpha, beta, sigma_eps, n_obs, df_resid,
    model_object, or None if insufficient data.
    """
    y = estimation_df[oil_ret_col].dropna()
    if len(y) < MIN_ESTIMATION_OBS:
        return None

    if model_type == "mean_adjusted" or market_ret_col is None:
        X = sm.add_constant(pd.Series(np.ones(len(y)), index=y.index))
        result = sm.OLS(y, X).fit()
        # For mean-adjusted, beta is effectively the mean
        mu = y.mean()
        return {
            "model_type": "mean_adjusted",
            "alpha": mu,
            "beta": 0.0,
            "sigma_eps": result.resid.std(ddof=1),
            "n_obs": len(y),
            "df_resid": result.df_resid,
            "model_object": result,
        }

    # Market model
    x = estimation_df.loc[y.index, market_ret_col].dropna()
    common_idx = y.index.intersection(x.index)
    y = y.loc[common_idx]
    x = x.loc[common_idx]

    if len(y) < MIN_ESTIMATION_OBS:
        return None

    X = sm.add_constant(x)
    result = sm.OLS(y, X).fit()

    return {
        "model_type": "market_model",
        "alpha": result.params.get("const", np.nan),
        "beta": result.params.get(market_ret_col, np.nan),
        "sigma_eps": result.resid.std(ddof=1),
        "n_obs": len(y),
        "df_resid": result.df_resid,
        "model_object": result,
    }


# ---------------------------------------------------------------------------
# AR computation
# ---------------------------------------------------------------------------
def compute_abnormal_returns(
    event_window_df: pd.DataFrame,
    oil_ret_col: str,
    market_ret_col: str | None,
    fitted_model: dict,
) -> pd.DataFrame:
    """Compute abnormal returns for each row in *event_window_df*."""
    df = event_window_df.copy()
    alpha = fitted_model["alpha"]
    beta = fitted_model["beta"]
    model_type = fitted_model["model_type"]

    df["actual_return"] = df[oil_ret_col].values

    if model_type == "mean_adjusted":
        df["expected_return"] = alpha
    else:
        df["expected_return"] = alpha + beta * df[market_ret_col].values

    df["abnormal_return"] = df["actual_return"] - df["expected_return"]
    return df


# ---------------------------------------------------------------------------
# CAR computation
# ---------------------------------------------------------------------------
def compute_car(
    ar_df: pd.DataFrame,
    sigma_eps: float,
    df_resid: int,
) -> dict:
    """Compute CAR and associated test statistics from an AR dataframe.

    CAR = sum(AR_t)
    SE(CAR) = sqrt(L) * sigma_eps
    t = CAR / SE(CAR)
    p = 2 * (1 - t_dist.cdf(|t|, df_resid))
    """
    ar_vals = ar_df["abnormal_return"].dropna().values
    L = len(ar_vals)
    if L == 0:
        return {
            "CAR": np.nan,
            "SE": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "window_length": 0,
            "significance": "",
        }

    car = float(np.sum(ar_vals))
    se_car = np.sqrt(L) * sigma_eps
    t_stat_val = car / se_car if se_car > 0 else np.nan
    if np.isnan(t_stat_val) or df_resid <= 0:
        p_val = np.nan
    else:
        p_val = 2.0 * (1.0 - t_dist.cdf(abs(t_stat_val), df_resid))

    return {
        "CAR": car,
        "SE": se_car,
        "t_stat": t_stat_val,
        "p_value": p_val,
        "window_length": L,
        "significance": add_significance_stars(p_val),
    }


# ---------------------------------------------------------------------------
# Interpretation helper
# ---------------------------------------------------------------------------
def _interpret(
    p_value: float,
    car: float,
    direction_expected: str,
    overlap_flag: bool,
    sufficient_sample: bool,
) -> str:
    """Return an interpretation flag string."""
    if not sufficient_sample:
        return "insufficient_sample"
    if overlap_flag:
        return "overlap_caution"
    if pd.isna(p_value) or p_value >= 0.05:
        return "not_significant"

    # p < 0.05: check direction
    if direction_expected == "positive" and car > 0:
        return "significant_expected_direction"
    if direction_expected == "negative" and car < 0:
        return "significant_expected_direction"
    return "significant_opposite_direction"


def _result_direction(car: float) -> str:
    if pd.isna(car):
        return "zero"
    if car > 0:
        return "positive"
    return "negative"


# ---------------------------------------------------------------------------
# Main event-study loop
# ---------------------------------------------------------------------------
def run_event_study(
    model: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Run event study for all verified events, oil columns, normal models,
    and event windows.  Return a results DataFrame.
    """
    model = model.copy()
    model["date"] = pd.to_datetime(model["date"])

    verified = events[events["_all_valid"]].copy() if "_all_valid" in events.columns else events.copy()

    normal_models = [
        ("market_model", MARKET_RET_COL),
        ("mean_adjusted", None),
    ]

    rows = []
    for _, ev in verified.iterrows():
        eid = ev["event_id"]
        t0 = ev["event_trading_index"]
        if pd.isna(t0):
            continue

        t0 = int(t0)
        est_start = t0 + ESTIMATION_WINDOW[0]
        est_end = t0 + ESTIMATION_WINDOW[1]

        # Subset estimation window
        est_mask = (model["trading_index"] >= est_start) & (
            model["trading_index"] <= est_end
        )
        estimation_df = model.loc[est_mask].copy()

        for oil_col in OIL_RET_COLS:
            if oil_col not in model.columns:
                continue

            for model_type, market_col in normal_models:
                if model_type == "market_model" and market_col not in model.columns:
                    continue

                fitted = fit_normal_return_model(
                    estimation_df, oil_col, market_col, model_type,
                )
                sufficient = fitted is not None

                for win_name, (w_start, w_end) in EVENT_WINDOWS.items():
                    ev_start = t0 + w_start
                    ev_end = t0 + w_end
                    ev_mask = (model["trading_index"] >= ev_start) & (
                        model["trading_index"] <= ev_end
                    )
                    event_df = model.loc[ev_mask].copy()

                    if sufficient:
                        ar_df = compute_abnormal_returns(
                            event_df, oil_col, market_col, fitted,
                        )
                        car_result = compute_car(
                            ar_df, fitted["sigma_eps"], fitted["df_resid"],
                        )
                    else:
                        ar_df = pd.DataFrame()
                        car_result = {
                            "CAR": np.nan, "SE": np.nan,
                            "t_stat": np.nan, "p_value": np.nan,
                            "window_length": 0, "significance": "",
                        }

                    car_val = car_result["CAR"]
                    p_val = car_result["p_value"]
                    overlap = bool(ev.get("overlap_flag", False))

                    rows.append({
                        "event_id": eid,
                        "event_title": ev.get("event_title", ""),
                        "event_type": ev.get("event_type", ""),
                        "direction_expected": ev.get("direction_expected", "uncertain"),
                        "oil_ret_col": oil_col,
                        "normal_model": model_type,
                        "market_ret_col": market_col if market_col else "none",
                        "event_window": win_name,
                        "estimation_start": est_start,
                        "estimation_end": est_end,
                        "event_window_start": ev_start,
                        "event_window_end": ev_end,
                        "n_estimation": (
                            fitted["n_obs"] if sufficient else 0
                        ),
                        "CAR": car_val,
                        "SE_CAR": car_result["SE"],
                        "t_stat": car_result["t_stat"],
                        "p_value": p_val,
                        "significance": car_result["significance"],
                        "overlap_flag": overlap,
                        "result_direction": _result_direction(car_val),
                        "data_source": model["data_source"].iloc[0]
                        if "data_source" in model.columns else "unknown",
                        "interpretation_flag": _interpret(
                            p_val,
                            car_val,
                            ev.get("direction_expected", "uncertain"),
                            overlap,
                            sufficient,
                        ),
                    })

    results = pd.DataFrame(rows)
    if results.empty:
        log_step("[INFO] Event study produced no results (no verified events?).")
    else:
        log_step(f"Event study complete: {len(results)} result rows.")
    return results


def main() -> None:
    ensure_directories()

    # --- Load data ---------------------------------------------------------
    model_path = DATA_PROCESSED / "model_daily.csv"
    events_path = DATA_PROCESSED / "event_table_final.csv"

    if not model_path.exists():
        log_step("[ERROR] model_daily.csv not found. Run 02_clean_data.py first.")
        return
    if not events_path.exists():
        log_step("[ERROR] event_table_final.csv not found. "
                 "Run 03_build_event_table.py first.")
        return

    model = read_csv_date(model_path, date_cols=["date"])
    events = read_csv_date(events_path, date_cols=["event_date_raw", "event_date_trading"])

    # Only keep verified events
    if "verification_status" in events.columns:
        events = events[events["verification_status"] == "verified"].copy()
    if events.empty:
        log_step("[INFO] No verified events. Skipping event study.")
        return

    # --- Run event study ---------------------------------------------------
    results = run_event_study(model, events)

    if results.empty:
        return

    # --- Save --------------------------------------------------------------
    save_csv(results, DATA_PROCESSED / "event_study_results.csv")
    save_excel(results, OUTPUT_TABLES / "table_03_event_study_car.xlsx")

    # --- Quick summary -----------------------------------------------------
    sig_mask = results["p_value"] < 0.05
    log_step(f"Significant (p<0.05) CAR rows: {sig_mask.sum()} / {len(results)}")

    log_step("04_event_study.py finished.")


if __name__ == "__main__":
    main()
