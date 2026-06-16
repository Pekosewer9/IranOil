"""Run the complete oil-conflict event-study pipeline.

Usage
-----
    python src/run_all.py                          # Full pipeline (auto-detect)
    python src/run_all.py --skip-download          # Skip EIA XLS reading
    python src/run_all.py --allow-synthetic-test   # Allow synthetic test data
    python src/run_all.py --stop-after-clean       # Stop after data cleaning
    python src/run_all.py --stop-after-events      # Stop after event table

Default formal pipeline:
    1. Prepare/read EIA real oil price data
    2. Clean data & compute log returns
    3. Validate event table
    4. If no verified events, STOP and tell user to fill in events
    5. Build event windows & dummies
    6. Event study (AR / CAR)
    7. ITS & multi-event regression
    8. Diagnostics (DW, BP, NW)
    9. Robustness checks
    10. Export tables
    11. Generate figures
    12. Print output file manifest
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"


def run_script(script_name: str, description: str) -> int:
    """Run a single Python script from src/ and return exit code."""
    print(f"\n{'=' * 60}")
    print(f"  STEP: {description}")
    print(f"  Running: python src/{script_name}")
    print(f"{'=' * 60}\n")
    result = subprocess.run(
        [sys.executable, str(SRC_DIR / script_name)],
        cwd=str(PROJECT_ROOT),
    )
    return result.returncode


def print_output_manifest() -> None:
    """Print all output files."""
    from config import DATA_PROCESSED, OUTPUT_FIGURES, OUTPUT_TABLES

    print("\n" + "=" * 60)
    print("  Pipeline Output Files")
    print("=" * 60)

    for label, directory in [
        ("Processed Data", DATA_PROCESSED),
        ("Tables", OUTPUT_TABLES),
        ("Figures", OUTPUT_FIGURES),
    ]:
        print(f"\n{label} ({directory}):")
        if directory.exists():
            files = sorted(f for f in directory.iterdir()
                          if f.is_file() and f.suffix != ".gitkeep")
            for f in files:
                size = f.stat().st_size
                print(f"  {f.name}  ({size:,} bytes)")
            if not files:
                print("  (empty)")
        else:
            print("  (directory not found)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oil Conflict Event Study — Full Pipeline"
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip EIA XLS reading (use existing fred_wti_brent.csv)"
    )
    parser.add_argument(
        "--allow-synthetic-test", action="store_true",
        help="Allow synthetic test data generation (NOT for research)"
    )
    parser.add_argument(
        "--stop-after-clean", action="store_true",
        help="Stop after data cleaning step"
    )
    parser.add_argument(
        "--stop-after-events", action="store_true",
        help="Stop after event table building step"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Oil Conflict Event Study — Full Pipeline")
    print(f"  Project root: {PROJECT_ROOT}")
    print(f"  Mode: {'synthetic test' if args.allow_synthetic_test else 'formal'}")
    print("=" * 60)

    from config import DATA_PROCESSED, DATA_RAW
    from utils import ensure_directories

    ensure_directories()

    # ── Step 0/1: Prepare oil price data ──────────────────────────────────
    csv_path = DATA_RAW / "fred_wti_brent.csv"
    xls_available = (
        (DATA_RAW / "RBRTEd.xls").exists()
        and (DATA_RAW / "RWTCd.xls").exists()
    )

    if args.skip_download:
        if not csv_path.exists():
            print("\n[ERROR] --skip-download specified but fred_wti_brent.csv not found.")
            print("  Run without --skip-download to generate from EIA XLS files.")
            return
        print("\n[INFO] --skip-download: Using existing fred_wti_brent.csv")

    elif xls_available:
        run_script("00_prepare_eia_data.py", "Prepare EIA XLS data")
        if not csv_path.exists():
            print("\n[ERROR] Failed to generate fred_wti_brent.csv from EIA XLS files.")
            return

    elif csv_path.exists():
        print("\n[INFO] EIA XLS files not found, but fred_wti_brent.csv exists.")
        print("  Using existing CSV. To refresh from XLS, place them in data_raw/.")

    else:
        # Try FRED download
        if args.allow_synthetic_test:
            print("\n[INFO] No real data found. Generating synthetic test data...")
            print("  WARNING: SYNTHETIC DATA — NOT FOR RESEARCH USE.")
            run_script("01_download_data.py", "Generate synthetic test data")
        else:
            print("\n[ERROR] No real oil price data found.")
            print("  Please place EIA .xls files in data_raw/ :")
            print("    data_raw/RBRTEd.xls  (Brent)")
            print("    data_raw/RWTCd.xls   (WTI)")
            print("  Or place a pre-downloaded CSV at:")
            print("    data_raw/fred_wti_brent.csv")
            return

    # ── Step 2: Clean data & compute returns ──────────────────────────────
    run_script("02_clean_data.py", "Clean data & compute returns")
    if args.stop_after_clean:
        print("\n[INFO] --stop-after-clean: Pipeline stopped.")
        print_output_manifest()
        return

    # ── Step 3: Build event table ─────────────────────────────────────────
    run_script("03_build_event_table.py", "Build event table & dummies")

    # Check if verified events exist
    events_final = DATA_PROCESSED / "event_table_final.csv"
    if events_final.exists():
        import pandas as pd
        ev = pd.read_csv(events_final)
        if "verification_status" in ev.columns:
            verified = ev[ev["verification_status"] == "verified"]
            if len(verified) == 0:
                print("\n" + "=" * 60)
                print("  Real oil price data has been processed.")
                print("  But data_raw/events_manual.csv has NO verified events.")
                print("  Please complete the event table, then run:")
                print("    python src/run_all.py --skip-download")
                print("=" * 60)
                if args.stop_after_events:
                    print_output_manifest()
                return

    if args.stop_after_events:
        print("\n[INFO] --stop-after-events: Pipeline stopped.")
        print_output_manifest()
        return

    # ── Steps 4-8: Full analysis ──────────────────────────────────────────
    steps = [
        ("04_event_study.py", "Event study (AR / CAR)"),
        ("05_its_regression.py", "ITS & multi-event regression"),
        ("06_diagnostics.py", "Diagnostics (DW, BP, NW)"),
        ("08_export_tables.py", "Export tables (incl. robustness)"),
        ("07_plot_results.py", "Plot figures"),
    ]

    for script, desc in steps:
        exit_code = run_script(script, desc)
        if exit_code != 0:
            print(f"\n[WARNING] {script} exited with code {exit_code}.")

    # ── Final manifest ────────────────────────────────────────────────────
    print_output_manifest()
    print("\nDone.")


if __name__ == "__main__":
    main()
