"""Tests for event-date-to-trading-day mapping."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils import map_to_next_trading_day


def make_trading_dates(*dates: str) -> pd.Series:
    """Helper: create a Series of trading dates."""
    return pd.Series([pd.Timestamp(d) for d in dates])


def test_event_on_trading_day_no_shift():
    """If the event date IS a trading day, return itself with shift=0."""
    trading = make_trading_dates("2025-01-02", "2025-01-03", "2025-01-06")
    td, shift = map_to_next_trading_day(pd.Timestamp("2025-01-03"), trading)
    assert td == pd.Timestamp("2025-01-03")
    assert shift == 0


def test_weekend_event_shifts_forward():
    """Saturday events should map to Monday."""
    trading = make_trading_dates("2025-01-03", "2025-01-06", "2025-01-07")
    td, shift = map_to_next_trading_day(pd.Timestamp("2025-01-04"), trading)  # Saturday
    assert td == pd.Timestamp("2025-01-06")
    assert shift == 2


def test_event_beyond_data_raises():
    """An event after all trading days should raise ValueError."""
    trading = make_trading_dates("2025-01-02", "2025-01-03")
    with pytest.raises(ValueError):
        map_to_next_trading_day(pd.Timestamp("2025-12-31"), trading)


def test_event_before_first_trading_day():
    """Event before the first trading day maps to the first trading day."""
    trading = make_trading_dates("2025-01-06", "2025-01-07")
    td, shift = map_to_next_trading_day(pd.Timestamp("2025-01-01"), trading)
    assert td == pd.Timestamp("2025-01-06")
    assert shift == 5


def test_no_backward_mapping():
    """Must not map backward — only forward (>= event date)."""
    trading = make_trading_dates("2025-01-02", "2025-01-03", "2025-01-06")
    # Event is Monday 2025-01-06, it must map to 2025-01-06, not 2025-01-03
    td, shift = map_to_next_trading_day(pd.Timestamp("2025-01-06"), trading)
    assert td == pd.Timestamp("2025-01-06")
    assert shift == 0
