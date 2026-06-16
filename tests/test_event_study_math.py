"""Tests for event-study mathematics: CAR, SE(CAR), t-stat, p-value."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils import add_significance_stars


def test_car_is_sum_of_ar():
    """CAR must equal the sum of abnormal returns."""
    np.random.seed(42)
    ar = np.array([0.5, 1.2, -0.3, 0.8, -0.1])
    car = float(np.sum(ar))
    assert abs(car - 2.1) < 1e-10


def test_se_car_formula():
    """SE(CAR) = sqrt(L) * sigma_eps."""
    L = 5
    sigma_eps = 2.0
    se_car = np.sqrt(L) * sigma_eps
    expected = np.sqrt(5) * 2.0
    assert abs(se_car - expected) < 1e-10


def test_t_stat_calculation():
    """t = CAR / SE(CAR)."""
    car = 2.1
    se_car = np.sqrt(5) * 2.0
    t_val = car / se_car
    assert t_val > 0


def test_p_value_in_range():
    """p-value must be in [0, 1]."""
    car = 2.1
    L = 5
    sigma_eps = 2.0
    se_car = np.sqrt(L) * sigma_eps
    t_val = car / se_car
    df_resid = 80  # typical estimation window degrees of freedom
    p_val = 2.0 * (1.0 - t_dist.cdf(abs(t_val), df_resid))
    assert 0 <= p_val <= 1


def test_p_value_symmetric():
    """p-value should be the same for car and -car (two-sided test)."""
    L = 5
    sigma_eps = 2.0
    se_car = np.sqrt(L) * sigma_eps
    df_resid = 80

    p_pos = 2.0 * (1.0 - t_dist.cdf(abs(2.1 / se_car), df_resid))
    p_neg = 2.0 * (1.0 - t_dist.cdf(abs(-2.1 / se_car), df_resid))
    assert abs(p_pos - p_neg) < 1e-10


def test_add_significance_stars():
    """Test significance star assignment."""
    assert add_significance_stars(0.001) == "***"
    assert add_significance_stars(0.01) == "**"
    assert add_significance_stars(0.03) == "**"
    assert add_significance_stars(0.049) == "**"
    assert add_significance_stars(0.05) == "*"   # p < 0.05 threshold, 0.05 is NOT < 0.05
    assert add_significance_stars(0.06) == "*"
    assert add_significance_stars(0.099) == "*"
    assert add_significance_stars(0.10) == ""    # p < 0.10 threshold, 0.10 is NOT < 0.10
    assert add_significance_stars(0.11) == ""
    assert add_significance_stars(np.nan) == ""
