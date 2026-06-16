"""Generate all figures for the paper and PPT.

Usage
-----
    python src/07_plot_results.py

Outputs (output/figures/):
    fig_01_price_with_events.png        (required)
    fig_02_return_with_events.png       (required)
    fig_03_car_bar.png                  (required)
    fig_04_event_car_heatmap.png        (required)
    fig_05_newey_west_compare.png       (required)
    fig_06_robustness_windows.png       (required)
    fig_07_breakpoints_optional.png     (optional)
    fig_08_strength_car_optional.png    (optional)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from config import (
    DATA_PROCESSED,
    EVENT_WINDOWS,
    MAIN_RET_COL,
    MARKET_RET_COL,
    OUTPUT_FIGURES,
)
from utils import add_significance_stars, ensure_directories, log_step, read_csv_date

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
})

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def _save_fig(fig, name: str) -> None:
    path = OUTPUT_FIGURES / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log_step(f"Saved {path}")


def _load_model() -> pd.DataFrame | None:
    p = DATA_PROCESSED / "model_daily.csv"
    if not p.exists():
        log_step(f"[WARNING] {p} not found.")
        return None
    return read_csv_date(p, date_cols=["date"])


def _load_events() -> pd.DataFrame | None:
    p = DATA_PROCESSED / "event_table_final.csv"
    if not p.exists():
        log_step(f"[WARNING] {p} not found.")
        return None
    df = read_csv_date(p, date_cols=["event_date_raw", "event_date_trading"])
    if "verification_status" in df.columns:
        df = df[df["verification_status"] == "verified"]
    return df


def _load_event_study() -> pd.DataFrame | None:
    p = DATA_PROCESSED / "event_study_results.csv"
    if not p.exists():
        return None
    return read_csv_date(p)


def _safe_sig(p_val) -> str:
    """Return significance stars, never 'nan'."""
    if pd.isna(p_val):
        return ""
    return add_significance_stars(p_val)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1: Price series with event markers (only major events labeled)
# ──────────────────────────────────────────────────────────────────────────────
def plot_price_with_events(
    model: pd.DataFrame,
    events: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(model["date"], model["brent_price"],
            label="Brent (USD/bbl)", linewidth=0.9, color=COLORS[0])
    ax.plot(model["date"], model["wti_price"],
            label="WTI (USD/bbl)", linewidth=0.9, color=COLORS[1])

    # Sort events by date for staggered label heights
    ev_sorted = events.sort_values("event_date_trading")
    # Major events get labels; all get vertical lines
    major_events = {"E04", "E06"}  # composite escalation + ceasefire
    n_events = len(ev_sorted)
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    # Assign staggered y-positions for labels to reduce overlap
    label_offsets = np.linspace(0.82, 0.98, n_events)

    for idx, (_, ev) in enumerate(ev_sorted.iterrows()):
        td = ev.get("event_date_trading")
        if pd.isna(td):
            continue
        eid = str(ev.get("event_id", ""))
        # Draw vertical line for all events
        ax.axvline(td, color="red", linestyle="--", alpha=0.4, linewidth=0.6)
        # Only label major events on the plot to avoid overlap
        if eid in major_events:
            label_y = y_min + y_range * label_offsets[idx]
            ax.annotate(
                eid, xy=(td, label_y),
                fontsize=7, color="darkred", fontweight="bold",
                ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="red", alpha=0.7),
            )

    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD/bbl)")
    ax.set_title("Crude Oil Spot Prices with Major Conflict Event Markers")
    ax.legend(loc="upper left")
    _save_fig(fig, "fig_01_price_with_events.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2: Return series — brent_ret and wti_ret only (no cl_ret)
# ──────────────────────────────────────────────────────────────────────────────
def plot_return_with_events(
    model: pd.DataFrame,
    events: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))

    # Only main analysis variables: brent_ret and wti_ret
    for col, color, label in [
        ("brent_ret", COLORS[0], "Brent Return"),
        ("wti_ret", COLORS[1], "WTI Return"),
    ]:
        if col in model.columns:
            ax.plot(model["date"], model[col], label=label,
                    linewidth=0.6, alpha=0.8, color=color)

    # Vertical lines for all event trading dates
    for _, ev in events.iterrows():
        td = ev.get("event_date_trading")
        if pd.notna(td):
            ax.axvline(td, color="red", linestyle="--", alpha=0.35, linewidth=0.5)

    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Log Return (%)")
    ax.set_title("Daily Oil Price Returns with Conflict Event Markers")
    ax.legend(fontsize=8, loc="lower left")
    _save_fig(fig, "fig_02_return_with_events.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3: CAR bar chart — fixed nan significance display
# ──────────────────────────────────────────────────────────────────────────────
def plot_car_bar(results: pd.DataFrame) -> None:
    sub = results[
        (results["normal_model"] == "market_model")
        & (results["oil_ret_col"] == MAIN_RET_COL)
    ].copy()
    if sub.empty:
        sub = results.copy()

    fig, ax = plt.subplots(figsize=(10, 5))
    windows = list(EVENT_WINDOWS.keys())
    events_ids = sorted(sub["event_id"].unique())

    x = np.arange(len(events_ids))
    width = 0.25

    for i, win in enumerate(windows):
        win_data = sub[sub["event_window"] == win]
        car_vals = []
        for eid in events_ids:
            row = win_data[win_data["event_id"] == eid]
            car_vals.append(row["CAR"].values[0] if not row.empty else 0)
        ax.bar(x + i * width, car_vals, width, label=f"Window {win}",
               color=COLORS[i])

        # Star annotations — never show nan
        for j, (eid, cv) in enumerate(zip(events_ids, car_vals)):
            row = win_data[win_data["event_id"] == eid]
            if not row.empty:
                p_val = row["p_value"].values[0]
                sig = _safe_sig(p_val)
            else:
                sig = ""
            if sig:
                offset = 0.15 if cv >= 0 else -0.20
                ax.text(x[j] + i * width, cv + offset,
                        sig, ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x + width)
    ax.set_xticklabels(events_ids)
    ax.set_xlabel("Event")
    ax.set_ylabel("CAR (%)")
    ax.set_title("Cumulative Abnormal Returns by Event and Window")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=8)
    _save_fig(fig, "fig_03_car_bar.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 4: CAR heatmap — fixed nan significance display
# ──────────────────────────────────────────────────────────────────────────────
def plot_car_heatmap(results: pd.DataFrame) -> None:
    sub = results[
        (results["normal_model"] == "market_model")
        & (results["oil_ret_col"] == MAIN_RET_COL)
    ].copy()
    if sub.empty:
        sub = results.copy()

    events_ids = sorted(sub["event_id"].unique())
    windows = list(EVENT_WINDOWS.keys())

    mat = np.zeros((len(windows), len(events_ids)))
    annot = np.empty((len(windows), len(events_ids)), dtype=object)
    for i, win in enumerate(windows):
        for j, eid in enumerate(events_ids):
            row = sub[(sub["event_window"] == win) & (sub["event_id"] == eid)]
            if not row.empty:
                mat[i, j] = row["CAR"].values[0]
                sig = _safe_sig(row["p_value"].values[0])
                annot[i, j] = f"{mat[i, j]:.2f}{sig}"
            else:
                mat[i, j] = 0
                annot[i, j] = "N/A"

    fig, ax = plt.subplots(figsize=(max(6, len(events_ids) * 1.2), 4))
    vmax = max(abs(mat.min()), abs(mat.max()))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(events_ids)))
    ax.set_xticklabels(events_ids)
    ax.set_yticks(range(len(windows)))
    ax.set_yticklabels(windows)
    ax.set_xlabel("Event")
    ax.set_ylabel("Window")
    ax.set_title("CAR Heatmap: Event x Window")

    for i in range(len(windows)):
        for j in range(len(events_ids)):
            ax.text(j, i, annot[i, j], ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label="CAR (%)")
    _save_fig(fig, "fig_04_event_car_heatmap.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 5: Newey-West vs OLS comparison
# ──────────────────────────────────────────────────────────────────────────────
def plot_newey_west_compare() -> None:
    p = DATA_PROCESSED / "multi_event_regression_results.csv"
    if not p.exists():
        log_step("[INFO] fig_05: data not found.")
        return
    df = read_csv_date(p)

    terms = df["term"].tolist()
    ols_se = df["std_err_ols"].values
    hac_se = df["std_err_hac"].values

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(terms))
    width = 0.35

    ax.bar(x - width / 2, ols_se, width, label="OLS SE", color=COLORS[0], alpha=0.85)
    ax.bar(x + width / 2, hac_se, width, label="HAC (Newey-West) SE",
           color=COLORS[1], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(terms, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Standard Error")
    ax.set_title("Standard Error Comparison: OLS vs Newey-West HAC")
    ax.legend()
    _save_fig(fig, "fig_05_newey_west_compare.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 6: Robustness — brent_ret + market_model only, deduplicated
# ──────────────────────────────────────────────────────────────────────────────
def plot_robustness_windows() -> None:
    p = DATA_PROCESSED / "robustness_results.csv"
    if not p.exists():
        log_step("[INFO] fig_06: robustness_results.csv not found.")
        return
    df = read_csv_date(p)

    # Only main specification: brent_ret + market_model
    sub = df[
        (df["oil_ret_col"] == MAIN_RET_COL)
        & (df["normal_model"] == "market_model")
    ].copy()
    if sub.empty:
        log_step("[INFO] fig_06: no brent_ret + market_model results.")
        return

    windows = list(EVENT_WINDOWS.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, win in zip(axes, windows):
        win_data = sub[sub["event_window"] == win].sort_values("event_id")
        if win_data.empty:
            ax.set_title(f"Window {win} (no data)")
            continue
        cars = win_data["CAR"].values
        labels = win_data["event_id"].values
        colors_bar = [COLORS[0] if c > 0 else COLORS[1] for c in cars]
        ax.bar(range(len(cars)), cars, color=colors_bar, alpha=0.85)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"Window: {win}")
        ax.set_xlabel("Event")
        if ax == axes[0]:
            ax.set_ylabel("CAR (%)")

        # Add significance stars on bars
        for j, (_, r) in enumerate(win_data.iterrows()):
            sig = _safe_sig(r.get("p_value", np.nan))
            if sig:
                cv = r["CAR"]
                offset = 0.12 if cv >= 0 else -0.18
                ax.text(j, cv + offset, sig, ha="center", fontsize=8,
                        fontweight="bold")

    fig.suptitle("CAR Robustness Across Event Windows (Brent, Market Model)",
                 fontsize=13)
    fig.tight_layout()
    _save_fig(fig, "fig_06_robustness_windows.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 7: Structural breakpoints (optional, requires ruptures)
# ──────────────────────────────────────────────────────────────────────────────
def plot_breakpoints_optional(model: pd.DataFrame) -> None:
    try:
        import ruptures as rpt
    except ImportError:
        log_step("[INFO] fig_07: ruptures not installed — skipping.")
        return

    if MAIN_RET_COL not in model.columns:
        return
    series = model[MAIN_RET_COL].dropna().values
    if len(series) < 30:
        return

    algo = rpt.Pelt(model="rbf").fit(series)
    result = algo.predict(pen=10)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(series, linewidth=0.6, color=COLORS[0])
    for bp in result[:-1]:
        ax.axvline(bp, color="red", linestyle="--", alpha=0.5, linewidth=0.6)

    ax.set_xlabel("Trading Day Index")
    ax.set_ylabel(f"{MAIN_RET_COL} (%)")
    ax.set_title("Structural Break Detection (PELT, exploratory only)")
    _save_fig(fig, "fig_07_breakpoints_optional.png")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 8: Event strength vs CAR (optional)
# ──────────────────────────────────────────────────────────────────────────────
def plot_strength_car_optional(
    event_study_results: pd.DataFrame,
    events: pd.DataFrame,
) -> None:
    if "event_strength" not in events.columns:
        log_step("[INFO] fig_08: 'event_strength' column not in event table — skipping.")
        return

    sub = event_study_results[
        (event_study_results["normal_model"] == "market_model")
        & (event_study_results["oil_ret_col"] == MAIN_RET_COL)
        & (event_study_results["event_window"] == "0_1")
    ].copy()

    merged = sub.merge(events[["event_id", "event_strength"]],
                       on="event_id", how="left")
    merged = merged.dropna(subset=["CAR", "event_strength"])
    if merged.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(merged["event_strength"], merged["CAR"],
               c=COLORS[0], alpha=0.7, s=60)
    for _, row in merged.iterrows():
        ax.text(row["event_strength"], row["CAR"],
                row["event_id"], fontsize=7, ha="left")

    ax.set_xlabel("Event Strength")
    ax.set_ylabel("CAR (%)")
    ax.set_title("Event Strength vs CAR (optional)")
    ax.axhline(0, color="gray", linewidth=0.5)
    _save_fig(fig, "fig_08_strength_car_optional.png")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ensure_directories()

    model = _load_model()
    events = _load_events()
    es_results = _load_event_study()

    # Required figures
    if model is not None and events is not None and not events.empty:
        log_step("Plotting fig_01: price with events...")
        plot_price_with_events(model, events)

        log_step("Plotting fig_02: returns with events...")
        plot_return_with_events(model, events)
    else:
        log_step("[INFO] Skipping fig_01/02: model or events not available.")

    if es_results is not None and not es_results.empty:
        log_step("Plotting fig_03: CAR bar chart...")
        plot_car_bar(es_results)

        log_step("Plotting fig_04: CAR heatmap...")
        plot_car_heatmap(es_results)
    else:
        log_step("[INFO] Skipping fig_03/04: event study results not available.")

    log_step("Plotting fig_05: Newey-West comparison...")
    plot_newey_west_compare()

    log_step("Plotting fig_06: robustness windows...")
    plot_robustness_windows()

    # Optional figures
    if model is not None:
        log_step("Plotting fig_07: breakpoints (optional)...")
        plot_breakpoints_optional(model)

    if es_results is not None and not es_results.empty and events is not None and not events.empty:
        log_step("Plotting fig_08: strength vs CAR (optional)...")
        plot_strength_car_optional(es_results, events)

    log_step("07_plot_results.py finished.")


if __name__ == "__main__":
    main()
