"""Tests for the risk measures (analysis/risk.py), checked by hand or against
the `ta` library."""

import math

import numpy as np
import pandas as pd
import pytest
import ta

from stockmind import config
from stockmind.analysis import risk


def make_prices(closes, spread=0.01, end="2026-11-27"):
    closes = pd.Series(closes, dtype=float)
    return pd.DataFrame({
        "date": pd.bdate_range(end=end, periods=len(closes)),
        "open": closes, "high": closes * (1 + spread), "low": closes * (1 - spread),
        "close": closes, "volume": 1_000_000,
    })


def random_walk(days=300, daily=0.02, seed=1, start=100.0):
    returns = np.random.default_rng(seed).normal(0, daily, days)
    return start * np.cumprod(1 + returns)


def test_true_range_includes_the_overnight_gap():
    prices = pd.DataFrame({"high": [11.0, 15.0, 9.0], "low": [9.0, 14.0, 8.0],
                           "close": [10.0, 14.5, 8.5]})
    # Day 2 gaps up: 15 - 10 = 5. Day 3 gaps down: 14.5 - 8 = 6.5.
    assert risk.true_range(prices).tolist() == [2.0, 5.0, 6.5]


def test_atr_by_hand():
    prices = pd.DataFrame({"high": [11.0, 12.0, 14.0], "low": [9.0, 10.0, 10.0],
                           "close": [10.0, 11.0, 12.0]})
    values = risk.atr(prices, window=2)
    # True ranges 2, 2, 4: first ATR (2 + 2) / 2, then (2 x 1 + 4) / 2.
    assert math.isnan(values[0])
    assert values[1:].tolist() == [2.0, 3.0]


def test_atr_matches_the_ta_library():
    prices = make_prices(random_walk())
    prices["high"] *= 1 + np.random.default_rng(2).uniform(0, 0.02, len(prices))
    expected = ta.volatility.AverageTrueRange(
        prices["high"], prices["low"], prices["close"], window=14).average_true_range()
    # `ta` writes 0 for the days before the first value.
    np.testing.assert_allclose(risk.atr(prices, 14)[13:], expected[13:], rtol=1e-9)


def test_atr_needs_enough_days():
    assert risk.atr(make_prices([100.0] * 5), 14).isna().all()


def test_volatility_and_value_at_risk():
    close = pd.Series([100.0, 110.0, 99.0])            # +10%, -10%
    assert risk.volatility(close) == pytest.approx(
        np.std([0.1, -0.1], ddof=1) * math.sqrt(250) * 100)

    returns = [-0.05] * 10 + [0.01] * 90               # 10% of days lose 5%
    close = pd.Series(100 * np.cumprod([1.0] + [1 + r for r in returns]))
    assert risk.value_at_risk(close) == pytest.approx(5.0, abs=0.01)
    assert risk.value_at_risk(pd.Series([1.0, 1.1, 1.2])) == 0.0   # never negative
    assert risk.volatility(pd.Series([1.0])) is None
    assert risk.value_at_risk(pd.Series([1.0])) is None


def test_max_drawdown_is_the_worst_fall_from_a_peak():
    assert risk.max_drawdown(pd.Series([100, 120, 90, 130, 117.0])) == pytest.approx(25.0)
    assert risk.max_drawdown(pd.Series([100, 110, 120.0])) == pytest.approx(0.0)


def test_beta_of_a_share_that_moves_twice_as_much():
    index_returns = np.random.default_rng(3).normal(0, 0.01, 200)
    index = make_prices(1000 * np.cumprod(1 + index_returns))
    share = make_prices(50 * np.cumprod(1 + 2 * index_returns))
    assert risk.beta(share, index, 100) == pytest.approx(2.0)
    # Days missing from the index do not shift the two against each other.
    holes = index.drop(index.index[[20, 50, 51, 120]])
    assert risk.beta(share, holes, 100) == pytest.approx(2.0, abs=0.02)


def test_beta_needs_enough_common_days():
    share, index = make_prices(random_walk(50)), make_prices(random_walk(50, seed=2))
    assert risk.beta(share, index, 100) is None
    assert risk.beta(share, pd.DataFrame(), 10) is None
    assert risk.beta(share, make_prices([100.0] * 50), 10) is None   # index never moves


def test_prices_before_a_split_are_not_used():
    prices = make_prices([500.0, 510.0, 505.0, 101.0, 102.0])   # a 5-for-1 split
    kept, broken = risk.since_last_break(prices)
    assert kept["close"].tolist() == [101.0, 102.0]
    assert kept.index.tolist() == [0, 1]
    assert broken == prices["date"][3]


def test_a_limit_down_day_is_not_a_split():
    prices = make_prices([100.0, 90.0, 81.0])                   # two -10% days
    kept, broken = risk.since_last_break(prices)
    assert len(kept) == 3 and broken is None


@pytest.mark.parametrize("value, expected", [(1, 0), (2, 0), (3, 50), (4, 100), (9, 100)])
def test_scale(value, expected):
    assert risk.scale(value, 2, 4) == expected


def test_market_states():
    calm = make_prices([1000 + i for i in range(250)])
    assert risk.market_state(calm)["state"] == "calm"

    # A slow fall of 12% / 20%: small daily moves, so only the fall counts.
    for fall, state in ((0.12, "nervous"), (0.20, "stressed")):
        path = np.concatenate([np.full(100, 1000.0), np.linspace(1000, 1000 * (1 - fall), 150)])
        found = risk.market_state(make_prices(path))
        assert found["state"] == state
        assert found["drawdown"] == pytest.approx(100 * fall, abs=0.1)

    # Daily swings of 2% without a fall: only volatility counts.
    swings = make_prices(1000 * np.where(np.arange(250) % 2, 1.0, 0.98))
    assert risk.market_state(swings)["state"] == "stressed"


def test_market_state_is_unknown_without_history():
    assert risk.market_state(pd.DataFrame())["state"] == "unknown"
    few = make_prices(random_walk(config.RISK_MIN_DAYS - 1))
    assert risk.market_state(few)["state"] == "unknown"
