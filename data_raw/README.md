# data_raw

This directory holds raw input data.

## Files

- `events_manual.csv` — manually verified conflict event table (template provided, fill in verified events before running the event study).
- `fred_wti_brent.csv` — downloaded by `01_download_data.py` from FRED.
- `yahoo_cl_f.csv` — downloaded by `01_download_data.py` from Yahoo Finance (optional).
- `controls_raw.csv` — downloaded control variables (optional, main pipeline runs without them).

## Important

Only events with `verification_status == "verified"` are included in the analysis.
The code will **never** fabricate event dates or sources.
