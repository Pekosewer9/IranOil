"""Build the final event table: validate, map to trading days,
construct event dummies, detect window overlaps.

Usage
-----
    python src/03_build_event_table.py

Inputs:
    - data_raw/events_manual.csv
    - data_processed/model_daily.csv

Outputs:
    - data_processed/event_table_final.csv
    - data_processed/model_daily.csv   (updated with event dummies)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import (
    DATA_PROCESSED,
    DATA_RAW,
    EVENT_WINDOWS,
)
from utils import (
    ensure_directories,
    log_step,
    map_to_next_trading_day,
    read_csv_date,
    save_csv,
)

# Allowed categorical values
ALLOWED_EVENT_TYPES = {
    "military_escalation",
    "energy_facility_risk",
    "hormuz_risk",
    "external_intervention",
    "ceasefire_or_negotiation",
}
ALLOWED_DIRECTIONS = {"positive", "negative", "uncertain"}
ALLOWED_STATUSES = {"verified", "uncertain", "excluded"}


def _generate_template() -> pd.DataFrame:
    """Generate an event-table template when none exists."""
    template = pd.DataFrame({
        "event_id": [f"E{i:02d}" for i in range(1, 6)],
        "event_date_raw": ["TODO"] * 5,
        "event_title": ["TODO"] * 5,
        "event_type": [
            "military_escalation",
            "energy_facility_risk",
            "hormuz_risk",
            "external_intervention",
            "ceasefire_or_negotiation",
        ],
        "direction_expected": ["positive", "positive", "positive", "uncertain", "negative"],
        "source_name_1": ["TODO"] * 5,
        "source_url_1": ["TODO"] * 5,
        "source_name_2": ["TODO"] * 5,
        "source_url_2": ["TODO"] * 5,
        "verification_status": ["uncertain"] * 5,
        "notes": ["Fill manually after verification"] * 5,
    })
    return template


def validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Add validation flags to the events table without filtering."""
    events = events.copy()

    # Check required columns
    required_cols = [
        "event_id", "event_date_raw", "event_title", "event_type",
        "direction_expected", "source_name_1", "source_url_1",
        "verification_status",
    ]
    for col in required_cols:
        if col not in events.columns:
            log_step(f"[ERROR] Required column '{col}' missing from events table.")
            events[col] = "TODO"

    # Validate each field
    events["_valid_type"] = events["event_type"].isin(ALLOWED_EVENT_TYPES)
    events["_valid_direction"] = events["direction_expected"].isin(ALLOWED_DIRECTIONS)
    events["_valid_status"] = events["verification_status"].isin(ALLOWED_STATUSES)
    events["_valid_date"] = (
        (events["event_date_raw"] != "TODO")
        & events["event_date_raw"].notna()
    )
    events["_valid_source"] = (
        (events["source_url_1"] != "TODO")
        & events["source_url_1"].notna()
    )
    events["_is_verified"] = events["verification_status"] == "verified"

    events["_all_valid"] = (
        events["_valid_type"]
        & events["_valid_direction"]
        & events["_valid_status"]
        & events["_valid_date"]
        & events["_valid_source"]
        & events["_is_verified"]
    )

    n_ok = events["_all_valid"].sum()
    log_step(f"Events validated: {n_ok} verified, "
             f"{len(events) - n_ok} excluded/incomplete.")
    return events


def map_events_to_trading_days(
    events: pd.DataFrame,
    model: pd.DataFrame,
) -> pd.DataFrame:
    """Map each verified event's raw date to the next trading day."""
    trading_dates = pd.to_datetime(model["date"].dropna().sort_values())
    events = events.copy()

    trading_dates_mapped = []
    shift_days_list = []
    is_trading_day_list = []

    for _, row in events.iterrows():
        if not row["_all_valid"]:
            trading_dates_mapped.append(pd.NaT)
            shift_days_list.append(np.nan)
            is_trading_day_list.append(False)
            continue

        raw_date = pd.to_datetime(row["event_date_raw"])
        try:
            td, shift = map_to_next_trading_day(raw_date, trading_dates)
            trading_dates_mapped.append(td)
            shift_days_list.append(shift)
            is_trading_day_list.append(shift == 0)
        except ValueError:
            log_step(f"[ERROR] Event {row['event_id']}: date {raw_date.date()} "
                     f"is after all trading days — excluding.")
            trading_dates_mapped.append(pd.NaT)
            shift_days_list.append(np.nan)
            is_trading_day_list.append(False)

    events["event_date_trading"] = trading_dates_mapped
    events["shift_days"] = shift_days_list
    events["is_trading_day"] = is_trading_day_list

    # Add trading index for verified events
    model_date_to_idx = dict(zip(pd.to_datetime(model["date"]), model["trading_index"]))
    trading_indices = []
    for td in events["event_date_trading"]:
        if pd.notna(td):
            trading_indices.append(model_date_to_idx.get(td, np.nan))
        else:
            trading_indices.append(np.nan)
    events["event_trading_index"] = trading_indices

    return events


def construct_event_dummies(
    model: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Add event dummy columns to model_daily for each event window."""
    model = model.copy()

    verified_events = events[events["_all_valid"]].copy()

    for _, ev in verified_events.iterrows():
        eid = ev["event_id"]
        t0 = ev["event_trading_index"]
        if pd.isna(t0):
            continue

        for win_name, (w_start, w_end) in EVENT_WINDOWS.items():
            col_name = f"D_{eid}_{win_name}"
            model[col_name] = 0
            t_start = int(t0) + w_start
            t_end = int(t0) + w_end
            mask = (model["trading_index"] >= t_start) & (
                model["trading_index"] <= t_end
            )
            model.loc[mask, col_name] = 1

    # event_any = union of all [0,1] window dummies
    d_cols = [c for c in model.columns if c.startswith("D_E") and c.endswith("_0_1")]
    if d_cols:
        model["event_any"] = model[d_cols].max(axis=1).fillna(0).astype(int)
    else:
        model["event_any"] = 0

    return model


def detect_event_window_overlap(
    events: pd.DataFrame,
    window: tuple[int, int] = (0, 1),
) -> pd.DataFrame:
    """Mark events whose event windows overlap.

    Uses the *window* (default [0,1]) to detect overlaps.  Adds an
    `overlap_flag` column to *events*.
    """
    events = events.copy()
    events["overlap_flag"] = False

    verified = events[events["_all_valid"]].copy()
    if len(verified) < 2:
        return events

    # Build intervals for each event
    intervals = []
    for _, ev in verified.iterrows():
        t0 = ev["event_trading_index"]
        if pd.isna(t0):
            continue
        intervals.append((
            ev["event_id"],
            int(t0) + window[0],
            int(t0) + window[1],
        ))

    # Check pairwise overlaps
    overlap_ids = set()
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            id_i, lo_i, hi_i = intervals[i]
            id_j, lo_j, hi_j = intervals[j]
            if lo_i <= hi_j and lo_j <= hi_i:
                overlap_ids.add(id_i)
                overlap_ids.add(id_j)

    events.loc[events["event_id"].isin(overlap_ids), "overlap_flag"] = True

    if overlap_ids:
        log_step(f"[INFO] Event window overlap detected for: {sorted(overlap_ids)}")
    else:
        log_step("[INFO] No event window overlaps detected.")

    return events


def main() -> None:
    ensure_directories()

    # --- Load or create events table ---------------------------------------
    events_path = DATA_RAW / "events_manual.csv"
    if not events_path.exists():
        log_step("[INFO] events_manual.csv not found. Generating template.")
        template = _generate_template()
        save_csv(template, events_path)
        log_step("=" * 60)
        log_step("Template created: data_raw/events_manual.csv")
        log_step("Please fill in verified conflict events, then re-run.")
        log_step("The pipeline will stop here until events are verified.")
        log_step("=" * 60)
        return

    events = read_csv_date(events_path, date_cols=["event_date_raw"])

    # --- Load model_daily --------------------------------------------------
    model_path = DATA_PROCESSED / "model_daily.csv"
    if not model_path.exists():
        log_step("[ERROR] model_daily.csv not found. Run 02_clean_data.py first.")
        raise FileNotFoundError(str(model_path))

    model = read_csv_date(model_path, date_cols=["date"])

    # --- Validate ----------------------------------------------------------
    events = validate_events(events)
    verified_n = events["_all_valid"].sum()

    if verified_n == 0:
        log_step("=" * 60)
        log_step("[INFO] No verified events found.")
        log_step("Please edit data_raw/events_manual.csv:")
        log_step("  1. Set verification_status = 'verified'")
        log_step("  2. Replace TODO with real dates and sources")
        log_step("  3. Ensure event_type and direction_expected are valid")
        log_step("The pipeline will skip event study and regressions.")
        log_step("=" * 60)
        # Still save the validated table for inspection
        save_csv(events, DATA_PROCESSED / "event_table_final.csv")
        return

    # --- Map to trading days -----------------------------------------------
    events = map_events_to_trading_days(events, model)
    log_step(f"Mapped {verified_n} events to trading days.")

    # --- Detect overlaps (using [0,1] window) ------------------------------
    events = detect_event_window_overlap(events, window=(0, 1))

    # --- Construct dummies -------------------------------------------------
    model = construct_event_dummies(model, events)
    save_csv(model, model_path)
    log_step(f"Updated model_daily.csv with event dummies "
             f"({len([c for c in model.columns if c.startswith('D_E')])} dummy cols).")

    # --- Save final event table --------------------------------------------
    # Drop internal validation columns, keep only public fields
    public_cols = [
        "event_id", "event_date_raw", "event_date_trading",
        "event_trading_index", "event_title", "event_type",
        "direction_expected", "source_name_1", "source_url_1",
        "source_name_2", "source_url_2", "verification_status",
        "is_trading_day", "shift_days", "overlap_flag", "notes",
    ]
    out_cols = [c for c in public_cols if c in events.columns]
    events_out = events[out_cols].copy()

    # --- Add inclusion flag and exclusion reason --------------------------
    def _get_exclusion_reason(row):
        if row.get("verification_status") != "verified":
            if row.get("verification_status") == "excluded":
                # Check if it's E05 (merged duplicate) or other
                if str(row.get("event_id", "")) == "E05":
                    return "merged_into_E04_duplicate_trading_day"
                return "excluded_by_verification_status"
            if row.get("verification_status") == "uncertain":
                return "uncertain_event_definition_excluded"
            return "not_verified"
        return "none"

    events_out["included_in_main_analysis"] = (
        events_out["verification_status"] == "verified"
    )
    events_out["exclusion_reason"] = events_out.apply(_get_exclusion_reason, axis=1)

    save_csv(events_out, DATA_PROCESSED / "event_table_final.csv")

    log_step("03_build_event_table.py finished.")


if __name__ == "__main__":
    main()
