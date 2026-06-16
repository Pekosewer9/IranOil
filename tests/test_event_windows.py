"""Tests for event window construction and overlap detection."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_window_0_1_contains_two_days():
    """Window [0, 1] should include the event day and one post day."""
    # Simulate a small model DataFrame
    model = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=10, freq="B"),
        "trading_index": range(10),
        "brent_ret": [0.1] * 10,
    })

    # Event at trading_index = 5
    t0 = 5
    win_start, win_end = 0, 1
    mask = (model["trading_index"] >= t0 + win_start) & (
        model["trading_index"] <= t0 + win_end
    )
    window_days = model.loc[mask, "trading_index"].tolist()
    assert len(window_days) == 2  # t=5 and t=6
    assert window_days == [5, 6]


def test_window_m1_3_contains_five_days():
    """Window [-1, 3] should include 5 trading indices."""
    model = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=15, freq="B"),
        "trading_index": range(15),
        "brent_ret": [0.1] * 15,
    })

    t0 = 7
    win_start, win_end = -1, 3
    mask = (model["trading_index"] >= t0 + win_start) & (
        model["trading_index"] <= t0 + win_end
    )
    window_days = model.loc[mask, "trading_index"].tolist()
    assert len(window_days) == 5  # indices 6, 7, 8, 9, 10
    assert window_days == [6, 7, 8, 9, 10]


def test_window_no_out_of_bounds():
    """Ensure we can detect when a window would fall outside the data range."""
    model = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=5, freq="B"),
        "trading_index": range(5),
        "brent_ret": [0.1] * 5,
    })

    t0 = 1
    win_start, win_end = -3, 5  # Would go -2 to 6
    t_start = t0 + win_start
    t_end = t0 + win_end
    assert t_start < 0  # Goes before data start
    assert t_end >= 5   # Goes past data end

    # The actual mask should only select rows within the data
    mask = (model["trading_index"] >= t_start) & (model["trading_index"] <= t_end)
    window_days = model.loc[mask, "trading_index"].tolist()
    # Only indices 0-4 are available
    assert all(0 <= i <= 4 for i in window_days)


def test_overlap_detection():
    """Two events with overlapping [0,1] windows should be detected."""
    # Simulate overlap detection logic
    intervals = [
        ("E01", 5, 6),   # Event 1: window [5, 6]
        ("E02", 6, 7),   # Event 2: window [6, 7] — overlaps with E01 at 6
    ]

    overlap_ids = set()
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            id_i, lo_i, hi_i = intervals[i]
            id_j, lo_j, hi_j = intervals[j]
            if lo_i <= hi_j and lo_j <= hi_i:
                overlap_ids.add(id_i)
                overlap_ids.add(id_j)

    assert "E01" in overlap_ids
    assert "E02" in overlap_ids
    assert len(overlap_ids) == 2


def test_no_overlap_when_separated():
    """Non-overlapping events should not be flagged."""
    intervals = [
        ("E01", 5, 6),
        ("E02", 10, 11),  # Far from E01
    ]

    overlap_ids = set()
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            id_i, lo_i, hi_i = intervals[i]
            id_j, lo_j, hi_j = intervals[j]
            if lo_i <= hi_j and lo_j <= hi_i:
                overlap_ids.add(id_i)
                overlap_ids.add(id_j)

    assert len(overlap_ids) == 0
