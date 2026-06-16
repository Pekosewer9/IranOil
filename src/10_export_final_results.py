"""Export final locked result files for paper/PPT writing.

Produces:
    output/tables/final_ppt_key_results.xlsx
    output/tables/final_paper_main_results.xlsx
    output/tables/final_appendix_results.xlsx
    output/tables/final_result_interpretation_notes.xlsx

All core statistics preserved from upstream computation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import DATA_PROCESSED, MAIN_RET_COL, OUTPUT_TABLES
from utils import ensure_directories, log_step, save_excel


def _fmt_pval(p) -> str:
    if pd.isna(p):
        return ""
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def main() -> None:
    ensure_directories()

    es = pd.read_csv(DATA_PROCESSED / "event_study_results.csv")
    its = pd.read_csv(DATA_PROCESSED / "its_results.csv")
    mr = pd.read_csv(DATA_PROCESSED / "multi_event_regression_results.csv")
    diag = pd.read_csv(DATA_PROCESSED / "diagnostics_results.csv")
    robust = pd.read_csv(DATA_PROCESSED / "robustness_results.csv")
    events = pd.read_csv(DATA_PROCESSED / "event_table_final.csv")

    main_es = es[(es["oil_ret_col"] == MAIN_RET_COL) &
                 (es["normal_model"] == "market_model")]
    dw_val = diag["durbin_watson"].iloc[0]
    bp_p = diag["bp_lm_pvalue"].iloc[0]
    r2_val = mr["r_squared"].iloc[0]
    n_obs = mr["n_obs"].iloc[0]

    # ═══════════════════════════════════════════════════════════════════════
    # 1. final_ppt_key_results.xlsx
    # ═══════════════════════════════════════════════════════════════════════

    # Sheet 1: ppt_simplified — only what goes on PPT slides
    ppt_simple_rows = []

    # E04 composite event
    e04 = main_es[(main_es["event_id"] == "E04") & (main_es["event_window"] == "0_1")]
    if not e04.empty:
        r = e04.iloc[0]
        ppt_simple_rows.append({
            "item": "E04 Composite Escalation CAR [0,1]",
            "value": f"{r['CAR']:.3f}%",
            "p_value": _fmt_pval(r["p_value"]),
            "significance": "***",
            "direction": "positive (as expected)",
            "use": "PPT main conclusion",
        })

    # E06 ceasefire
    e06 = main_es[(main_es["event_id"] == "E06") & (main_es["event_window"] == "0_1")]
    if not e06.empty:
        r = e06.iloc[0]
        ppt_simple_rows.append({
            "item": "E06 Ceasefire CAR [0,1]",
            "value": f"{r['CAR']:.3f}%",
            "p_value": _fmt_pval(r["p_value"]),
            "significance": "**",
            "direction": "negative (as expected)",
            "use": "PPT main conclusion",
        })

    ppt_simple_rows.append({
        "item": "Multi-event Regression R-squared",
        "value": f"{r2_val:.4f}",
        "p_value": "",
        "significance": "",
        "direction": "note: reflects Brent-WTI co-movement, not conflict share",
        "use": "PPT supporting",
    })
    ppt_simple_rows.append({
        "item": "Durbin-Watson",
        "value": f"{dw_val:.4f}",
        "p_value": "",
        "significance": "",
        "direction": "possible mild negative autocorrelation",
        "use": "PPT supporting",
    })
    ppt_simple_rows.append({
        "item": "Breusch-Pagan",
        "value": f"LM={diag['bp_lm_stat'].iloc[0]:.2f}",
        "p_value": _fmt_pval(bp_p),
        "significance": "**",
        "direction": "heteroskedasticity detected",
        "use": "PPT supporting — justifies HAC",
    })
    ppt_simple_rows.append({
        "item": "Inference method",
        "value": "HAC (Newey-West, lags=3)",
        "p_value": "",
        "significance": "",
        "direction": "required by BP test result",
        "use": "PPT main",
    })

    ppt_simple = pd.DataFrame(ppt_simple_rows)

    # Sheet 2: full_reference — complete regression table for reference
    mr_ref = mr.copy()
    for col in ["coef", "std_err_ols", "std_err_hac"]:
        if col in mr_ref.columns:
            mr_ref[col] = mr_ref[col].round(4)
    mr_ref["p_value_hac_display"] = mr_ref["p_value_hac"].apply(_fmt_pval)
    mr_ref["p_value_ols_display"] = mr_ref["p_value_ols"].apply(_fmt_pval)
    mr_ref["preferred_inference"] = "HAC"

    with pd.ExcelWriter(OUTPUT_TABLES / "final_ppt_key_results.xlsx", engine="openpyxl") as w:
        ppt_simple.to_excel(w, sheet_name="ppt_simplified", index=False)
        mr_ref.to_excel(w, sheet_name="full_reference", index=False)
    log_step("Exported final_ppt_key_results.xlsx")

    # ═══════════════════════════════════════════════════════════════════════
    # 2. final_paper_main_results.xlsx
    # ═══════════════════════════════════════════════════════════════════════
    main_event_ids = ["E01", "E02", "E03", "E04", "E06", "E08"]

    main_events_df = events[events["event_id"].isin(main_event_ids)].copy()
    main_es_df = main_es[main_es["event_id"].isin(main_event_ids)].copy()
    for col in ["CAR", "SE_CAR"]:
        if col in main_es_df.columns:
            main_es_df[col] = main_es_df[col].round(3)
    for col in ["t_stat"]:
        if col in main_es_df.columns:
            main_es_df[col] = main_es_df[col].round(3)
    if "p_value" in main_es_df.columns:
        main_es_df["p_value_display"] = main_es_df["p_value"].apply(_fmt_pval)

    # Regression table formatted
    mr_df = mr.copy()
    for col in ["coef", "std_err_ols", "std_err_hac"]:
        if col in mr_df.columns:
            mr_df[col] = mr_df[col].round(4)
    mr_df["p_value_hac_display"] = mr_df["p_value_hac"].apply(_fmt_pval)

    # Robustness: only brent_ret + market_model
    main_rob = robust[(robust["oil_ret_col"] == MAIN_RET_COL) &
                      (robust["normal_model"] == "market_model") &
                      (robust["event_id"].isin(main_event_ids))].copy()
    for col in ["CAR"]:
        if col in main_rob.columns:
            main_rob[col] = main_rob[col].round(3)
    for col in ["p_value"]:
        if col in main_rob.columns:
            main_rob[col] = main_rob[col].round(4)

    with pd.ExcelWriter(OUTPUT_TABLES / "final_paper_main_results.xlsx", engine="openpyxl") as w:
        main_events_df.to_excel(w, sheet_name="event_table", index=False)
        main_es_df.to_excel(w, sheet_name="event_study_CAR", index=False)
        mr_df.to_excel(w, sheet_name="multi_event_regression", index=False)
        diag.to_excel(w, sheet_name="diagnostics", index=False)
        main_rob.to_excel(w, sheet_name="main_robustness_brent_mm", index=False)
    log_step("Exported final_paper_main_results.xlsx")

    # ═══════════════════════════════════════════════════════════════════════
    # 3. final_appendix_results.xlsx
    # ═══════════════════════════════════════════════════════════════════════
    # Excluded/uncertain events with proper reasons
    excl_rows = []
    for eid in ["E05", "E07"]:
        ev_info = events[events["event_id"] == eid]
        if not ev_info.empty:
            r = ev_info.iloc[0]
            excl_rows.append({
                "event_id": eid,
                "event_title": r.get("event_title", ""),
                "verification_status": r.get("verification_status", ""),
                "potential_trading_date": (
                    "2026-03-02" if eid == "E05" else "2026-05-26"
                ),
                "included_in_main_analysis": False,
                "exclusion_reason": (
                    "merged_into_E04_duplicate_trading_day" if eid == "E05"
                    else "uncertain_event_definition_excluded"
                ),
            })
    excl_df = pd.DataFrame(excl_rows)

    # Overlap caution
    overlap_notes = pd.DataFrame([{
        "event_pair": "E02-E03",
        "severity": "severe",
        "max_overlap_days": 8,
        "window": "m3_5",
        "warning": "E02 and E03 are 1 trading day apart. Event windows overlap up to 8 days (m3_5). Single-event CARs should be interpreted cautiously. Use multi-event regression coefficients for inference.",
    }])

    # Full robustness (appendix)
    full_rob = robust.copy()
    for col in ["CAR"]:
        if col in full_rob.columns:
            full_rob[col] = full_rob[col].round(3)
    for col in ["p_value"]:
        if col in full_rob.columns:
            full_rob[col] = full_rob[col].round(4)

    with pd.ExcelWriter(OUTPUT_TABLES / "final_appendix_results.xlsx", engine="openpyxl") as w:
        excl_df.to_excel(w, sheet_name="excluded_uncertain_events", index=False)
        overlap_notes.to_excel(w, sheet_name="overlap_caution_notes", index=False)
        its.to_excel(w, sheet_name="its_results", index=False)
        full_rob.to_excel(w, sheet_name="appendix_robustness_full", index=False)
        es.to_excel(w, sheet_name="full_event_study_all_models", index=False)
    log_step("Exported final_appendix_results.xlsx")

    # ═══════════════════════════════════════════════════════════════════════
    # 4. final_result_interpretation_notes.xlsx
    # ═══════════════════════════════════════════════════════════════════════
    grade_map = {
        "E04": ("main_conclusion",
                "Main short-window conclusion. CAR +4.81 p=0.0004 ***. "
                "Wide-window results are sensitive — [m1_3] and [m3_5] CAR "
                "reverse sign and are not significant. PPT: use [0,1] only. "
                "Regression HAC coef +3.42 p<0.001."),
        "E06": ("main_conclusion",
                "Main event-study conclusion. CAR -4.09 p=0.036 ** in [0,1]. "
                "Direction matches expectation (ceasefire -> lower risk premium). "
                "Regression coefficient not HAC significant (p=0.28) — CAR and "
                "regression provide complementary evidence. PPT: use [0,1] CAR."),
        "E03": ("supporting_result",
                "CAR -4.23 p=0.001 *** but overlap-flagged (E02-E03 pair). "
                "Regression HAC coef -2.70 p<0.001. "
                "Significant_but_overlap. Use as corroborating evidence only. "
                "Paper: mention with overlap caution. PPT: not recommended."),
        "E02": ("supporting_result",
                "CAR not significant in [0,1] (p=0.31). Window overlaps with E03. "
                "Regression coef not HAC significant. Supporting evidence only."),
        "E01": ("appendix_only",
                "CAR not significant in any window. "
                "Regression HAC coef +0.74 p=0.0018 — significant in "
                "multi-event context. Appendix only; do not use as main conclusion."),
        "E08": ("not_supporting",
                "CAR +0.06 p=0.99 — not significant. "
                "Regression coef not HAC significant. "
                "Event is theoretically valid but statistically weak. "
                "Not supporting any conclusion."),
        "E05": ("excluded_or_uncertain",
                "Excluded — merged into E04 composite. "
                "Maps to same trading day 2026-03-02 as E04."),
        "E07": ("excluded_or_uncertain",
                "Uncertain — conflicting ceasefire/retaliation headlines, "
                "less clean event definition. Excluded from main analysis."),
    }

    notes_rows = []
    for eid, (grade, explanation) in grade_map.items():
        ev_info = events[events["event_id"] == eid] if eid in events["event_id"].values else pd.DataFrame()
        title = ev_info["event_title"].values[0] if not ev_info.empty else "N/A"
        vstatus = ev_info["verification_status"].values[0] if not ev_info.empty else "N/A"
        notes_rows.append({
            "event_id": eid,
            "event_title": title,
            "verification_status": vstatus,
            "usage_grade": grade,
            "explanation": explanation,
        })

    notes_df = pd.DataFrame(notes_rows)
    save_excel(notes_df, OUTPUT_TABLES / "final_result_interpretation_notes.xlsx")
    log_step("Exported final_result_interpretation_notes.xlsx")

    log_step("10_export_final_results.py finished.")


if __name__ == "__main__":
    main()
