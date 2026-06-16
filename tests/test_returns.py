"""Tests for log-return calculation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils import calc_log_return


def test_log_return_formula():
    """Verify 100 * log(P_t / P_{t-1}) is computed correctly."""
    df = pd.DataFrame({"price": [100.0, 101.0, 102.01, 100.0]})
    df = calc_log_return(df, "price", "ret")

    # First row should be NaN
    assert np.isnan(df.loc[0, "ret"])

    # 100 * log(101/100) ≈ 100 * 0.00995033 ≈ 0.995
    assert abs(df.loc[1, "ret"] - 0.995) < 0.01

    # 100 * log(102.01/101) ≈ 100 * 0.00995 ≈ 0.995
    assert abs(df.loc[2, "ret"] - 0.995) < 0.01

    # 100 * log(100/102.01) ≈ 100 * -0.01990 ≈ -1.99
    assert df.loc[3, "ret"] < 0


def test_log_return_negative_price_raises():
    """Prices <= 0 must raise ValueError."""
    df = pd.DataFrame({"price": [100.0, 0.0, 50.0]})
    with pytest.raises(ValueError):
        calc_log_return(df, "price", "ret")

    df2 = pd.DataFrame({"price": [100.0, -1.0, 50.0]})
    with pytest.raises(ValueError):
        calc_log_return(df2, "price", "ret")


def test_log_return_first_row_nan():
    """First row of return series must be NaN."""
    df = pd.DataFrame({"price": [100.0, 101.0, 102.0]})
    df = calc_log_return(df, "price", "ret")
    assert np.isnan(df.loc[0, "ret"])
    assert not np.isnan(df.loc[1, "ret"])
    assert not np.isnan(df.loc[2, "ret"])


def test_log_return_not_price_diff():
    """Ensure log return is NOT the same as simple price difference."""
    df = pd.DataFrame({"price": [100.0, 110.0, 90.0]})
    df = calc_log_return(df, "price", "ret")
    diff = df["price"].diff()
    # They should be correlated but different — verify neither is identical
    assert not np.allclose(
        df["ret"].dropna().values,
        diff.dropna().values,
        atol=0.01,
    )
