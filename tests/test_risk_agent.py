"""Tests for the Risk Management Agent (Agent 6), offline.

Agent 5's decision is hand-made. Prices are built so that the ATR, and so
the stop-loss and the position size, can be worked out by hand.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from stockmind import config
from stockmind.agents.data_collection import CompanyData, SectorPeers
from stockmind.agents.decision_making import CONTRIBUTION_COLUMNS, Decision
from stockmind.agents.risk_management import (
    MEASURE_COLUMNS,
    SIZING_COLUMNS,
    RiskManagementAgent,
    level_of,
)
from stockmind.analysis.scoring import BUY, HOLD, SELL
from stockmind.data.market_clock import PKT, MarketClock

LAST_DAY = "2026-11-27"                                # a Friday
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=PKT)        # Saturday


def decision(signal=BUY, confidence=60.0, ticker="TEST", warnings=()):
    return Decision(
        ticker=ticker, signal=signal, confidence=confidence, score=0.3,
        decision_score=65.0, agreement="agree",
        contributions=pd.DataFrame(columns=CONTRIBUTION_COLUMNS), weights={},
        technical=None, fundamental=None, sentiment=None, summary="",
        warnings=list(warnings))


def flat_prices(days=300, price=100.0, spread=1.0, volume=1_000_000, end=LAST_DAY):
    """Closes never move; every day's range is 2 x spread, so ATR = 2 x spread."""
    return pd.DataFrame({
        "date": pd.bdate_range(end=end, periods=days), "open": price,
        "high": price + spread, "low": price - spread, "close": price,
        "volume": volume,
    })


def walk(days=300, daily=0.02, seed=1, start=100.0, end=LAST_DAY):
    """Random prices within PSX's daily limit of 10%."""
    moves = np.random.default_rng(seed).normal(0, daily, days).clip(-0.1, 0.1)
    close = start * np.cumprod(1 + moves)
    return pd.DataFrame({
        "date": pd.bdate_range(end=end, periods=days), "open": close,
        "high": close * (1 + daily), "low": close * (1 - daily), "close": close,
        "volume": 1_000_000,
    })


CALM_MARKET = flat_prices(price=170_000.0, spread=100.0).assign(
    close=lambda t: 170_000 + np.arange(len(t)) + np.arange(len(t)) % 2)


def company(prices, index=CALM_MARKET, ticker="TEST", payouts=None):
    empty = pd.DataFrame()
    return CompanyData(
        ticker=ticker, prices=prices, price_issues=empty, profile={},
        financials=empty, ratios=empty, income_statement=empty, balance_sheet=empty,
        payouts=empty if payouts is None else payouts, dividend_history=empty,
        peers=SectorPeers.empty(), market_index=index)


def make_agent(now=NOW, **settings):
    """An agent whose clock says it is `now`."""
    agent = RiskManagementAgent(clock=MarketClock(now=lambda: now), **settings)
    agent._now = lambda: pd.Timestamp(now).tz_localize(None)
    return agent


@pytest.fixture
def agent():
    return make_agent()


# --- stop-loss and size ------------------------------------------------------

def test_stop_loss_and_position_by_hand(agent):
    # Range 2 a day at a price of 100: ATR 2, stop 3 x 2 = 6 below. Losing 1%
    # of the capital at 6% allows 16.67%. Low risk, calm market, full confidence.
    result = agent.assess(decision(BUY, 60), company(flat_prices()))

    assert result.atr == pytest.approx(2.0)
    assert result.stop_loss == pytest.approx(94.0)
    assert result.stop_distance_pct == pytest.approx(6.0)
    assert result.position_pct == pytest.approx(16.67)
    assert result.max_loss_pct == pytest.approx(1.0)
    assert result.verdict == "approved"
    assert result.risk_level == "LOW"
    assert result.price == 100.0
    assert result.price_date == pd.Timestamp(LAST_DAY)
    assert result.risk_warnings == []


def test_a_more_volatile_share_gets_a_wider_stop_and_a_smaller_position(agent):
    calm = agent.assess(decision(), company(flat_prices(spread=1.0)))
    wild = agent.assess(decision(), company(flat_prices(spread=2.0)))

    assert wild.stop_loss < calm.stop_loss
    assert wild.position_pct == pytest.approx(calm.position_pct / 2, abs=0.01)
    assert wild.max_loss_pct == calm.max_loss_pct


def test_a_calm_spell_does_not_tighten_the_stop(agent):
    prices = flat_prices(spread=2.0)                      # ATR 4 for most of the year
    prices.loc[prices.index[-40:], ["high", "low"]] = [100.5, 99.5]
    result = agent.assess(decision(), company(prices))
    assert result.stop_distance_pct == pytest.approx(12.0, abs=0.1)  # 3 x 4, not 3 x ~1


def test_the_position_is_capped(agent):
    result = agent.assess(decision(), company(flat_prices(spread=0.5)))  # 33% before
    assert result.position_pct == config.RISK_MAX_POSITION
    assert result.verdict == "reduced"
    assert result.sizing["step"].tolist()[-1] == "maximum"


def test_low_confidence_reduces_the_position(agent):
    full = agent.assess(decision(BUY, 60), company(flat_prices()))
    half = agent.assess(decision(BUY, 30), company(flat_prices()))
    more = agent.assess(decision(BUY, 90), company(flat_prices()))

    assert half.position_pct == pytest.approx(full.position_pct / 2, abs=0.01)
    assert half.verdict == "reduced"
    assert more.position_pct == full.position_pct         # never above full size


def test_a_high_risk_share_is_reduced_and_flagged(agent):
    result = agent.assess(decision(), company(walk(daily=0.05)))

    assert result.risk_level == "HIGH"
    assert result.verdict == "reduced"
    assert "risk level" in result.sizing["step"].tolist()
    assert any("HIGH RISK" in w for w in result.risk_warnings)
    base = result.sizing.set_index("step")["position_pct"]
    assert base["risk level"] == pytest.approx(0.75 * base["volatility"], abs=0.02)


@pytest.mark.parametrize("fall, state, factor", [(0.12, "nervous", 0.75),
                                                 (0.20, "stressed", 0.5)])
def test_a_falling_market_reduces_the_position(agent, fall, state, factor):
    index = flat_prices(price=1000.0)
    index["close"] = np.concatenate([np.full(100, 1000.0),
                                     np.linspace(1000, 1000 * (1 - fall), 200)])
    result = agent.assess(decision(), company(flat_prices(), index))

    assert result.market["state"] == state
    assert result.position_pct == pytest.approx(16.67 * factor, abs=0.02)
    assert any(f"the market is {state}" in w for w in result.risk_warnings)


def test_own_limits_can_be_set():
    careful = make_agent(risk_per_trade=0.5).assess(decision(), company(flat_prices()))
    assert careful.position_pct == pytest.approx(8.33)
    assert careful.max_loss_pct == pytest.approx(0.5)
    capped = make_agent(max_position=5).assess(decision(), company(flat_prices()))
    assert capped.position_pct == 5.0


@pytest.mark.parametrize("settings", [
    {"risk_per_trade": 0}, {"risk_per_trade": 101}, {"risk_per_trade": float("nan")},
    {"max_position": -1}, {"max_position": 101}])
def test_invalid_limits_are_rejected(settings):
    with pytest.raises(ValueError):
        RiskManagementAgent(**settings)


# --- with a capital ----------------------------------------------------------

def test_shares_for_a_capital(agent):
    result = agent.assess(decision(), company(flat_prices()), capital=100_000)
    assert result.shares == 166                           # 16,667 / 100, rounded down
    assert result.position_value == 16_600
    assert result.position_pct == pytest.approx(16.6)
    assert result.max_loss_pct <= config.RISK_PER_TRADE
    assert "166 shares" in result.summary


def test_a_position_must_be_sellable(agent):
    # 2,000 shares a day x 100 = PKR 200,000; 5% of it = 10,000 = 1% of 1m.
    result = agent.assess(decision(), company(flat_prices(volume=2_000)),
                          capital=1_000_000)
    assert result.position_pct == pytest.approx(1.0)
    assert result.shares == 100
    assert result.verdict == "reduced"
    assert result.sizing["step"].tolist()[-1] == "liquidity"


def test_a_capital_too_small_for_one_share(agent):
    result = agent.assess(decision(), company(flat_prices()), capital=300)
    assert (result.shares, result.position_pct, result.verdict) == (0, 0.0, "not advised")
    assert any("less than the price of one share" in w for w in result.risk_warnings)


@pytest.mark.parametrize("capital", [0, -5, float("nan"), float("inf")])
def test_invalid_capital_is_rejected(agent, capital):
    with pytest.raises(ValueError):
        agent.assess(decision(), company(flat_prices()), capital=capital)


# --- verdicts ----------------------------------------------------------------

def test_hold_gets_a_stop_for_existing_holders_but_no_position(agent):
    result = agent.assess(decision(HOLD, 40), company(flat_prices()), capital=100_000)
    assert result.verdict == "no new position"
    assert (result.position_pct, result.shares) == (0.0, 0)
    assert result.stop_loss == pytest.approx(94.0)
    assert "existing holding" in result.summary


def test_sell_means_exit_without_a_stop(agent):
    result = agent.assess(decision(SELL, 40), company(flat_prices()))
    assert result.verdict == "exit"
    assert result.stop_loss is None
    assert result.position_pct == 0.0
    weak = agent.assess(decision(SELL, 10), company(flat_prices()))
    assert weak.verdict == "review"


def test_an_uncertain_buy_is_not_advised(agent):
    result = agent.assess(decision(BUY, 14), company(flat_prices()))
    assert result.verdict == "not advised"
    assert result.position_pct == 0.0
    assert any("confidence of 14% is below the minimum" in w for w in result.risk_warnings)
    # Exactly the minimum is enough.
    edge = agent.assess(decision(BUY, config.RISK_MIN_CONFIDENCE), company(flat_prices()))
    assert edge.position_pct > 0


@pytest.mark.parametrize("signal", [BUY, HOLD, SELL])
def test_agent_5s_signal_and_confidence_are_never_changed(agent, signal):
    made = decision(signal, 33.0, warnings=["TEST: from agent 5"])
    result = agent.assess(made, company(walk(daily=0.06)))
    assert (result.signal, result.confidence) == (signal, 33.0)
    assert result.decision is made
    assert "TEST: from agent 5" in result.warnings
    assert "TEST: from agent 5" not in result.risk_warnings


# --- missing or unusual data -------------------------------------------------

def test_no_prices(agent):
    result = agent.assess(decision(), company(pd.DataFrame()))
    assert result.risk_level == "UNKNOWN"
    assert result.verdict == "not advised"
    assert (result.price, result.stop_loss, result.position_pct) == (None, None, 0.0)
    assert any("no price data" in w for w in result.risk_warnings)


def test_too_little_history(agent):
    result = agent.assess(decision(), company(flat_prices(days=config.RISK_MIN_DAYS - 1)))
    assert result.risk_level == "UNKNOWN"
    assert result.verdict == "not advised"
    assert result.stop_loss is None
    assert any("usable trading days" in w for w in result.risk_warnings)


def test_a_missing_index_is_reported_and_reduces_the_position(agent):
    result = agent.assess(decision(), company(flat_prices(), index=pd.DataFrame()))
    assert result.market["state"] == "unknown"
    assert result.position_pct == pytest.approx(12.5)          # 16.67 x 0.75
    assert pd.isna(result.measures.set_index("measure").at["beta", "score"])
    assert any("Beta vs KSE-100" in w for w in result.risk_warnings)


def test_old_prices_block_a_buy():
    later = make_agent(now=datetime(2026, 12, 20, 12, 0, tzinfo=PKT))
    result = later.assess(decision(), company(flat_prices()))
    assert result.verdict == "not advised"
    assert any("too old to act on" in w for w in result.risk_warnings)


def test_an_unfinished_session_sets_the_price_but_not_the_risk():
    prices = flat_prices()                                  # the last day is a Friday
    prices.loc[prices.index[-1], ["close", "high", "low"]] = [105.0, 105.0, 105.0]
    during = make_agent(now=datetime(2026, 11, 27, 11, 0, tzinfo=PKT))
    result = during.assess(decision(), company(prices))

    assert result.price == 105.0
    assert result.atr == pytest.approx(2.0)                 # from finished days only
    assert result.stop_loss == pytest.approx(99.0)
    assert result.period == "daily prices to 2026-11-26"


def test_prices_before_a_split_are_ignored(agent):
    prices = flat_prices(days=350)
    prices.loc[:149, ["open", "high", "low", "close"]] *= 5  # 5-for-1 split, 200 days ago
    result = agent.assess(decision(), company(prices))

    assert result.risk_level == "LOW"                       # not an 80% crash
    assert result.measures.set_index("measure").at["max_drawdown", "value"] == 0
    assert any("looks like a share split" in w for w in result.risk_warnings)


def test_a_recent_split_leaves_too_little_history(agent):
    prices = flat_prices()
    prices.loc[:279, ["open", "high", "low", "close"]] *= 5
    result = agent.assess(decision(), company(prices))
    assert result.risk_level == "UNKNOWN"
    assert result.verdict == "not advised"


def test_bonus_issues_are_adjusted(agent):
    prices = flat_prices()
    ex = prices["date"].iloc[200]
    earlier = prices["date"] < ex
    prices.loc[earlier, ["open", "high", "low", "close"]] *= 1.1
    payouts = pd.DataFrame({"bonus_pct": [10.0], "details": ["10% bonus"],
                            "book_closure_start": [prices["date"].iloc[201]]})
    result = agent.assess(decision(), company(prices, payouts=payouts))
    assert result.measures.set_index("measure").at["max_drawdown", "value"] == (
        pytest.approx(0, abs=1e-6))


def test_decision_and_data_must_be_for_the_same_company(agent):
    with pytest.raises(ValueError):
        agent.assess(decision(ticker="OGDC"), company(flat_prices(), ticker="MEBL"))


# --- backtesting -------------------------------------------------------------

def test_as_of_never_sees_later_prices(agent):
    prices, index = walk(days=400), walk(days=400, daily=0.01, seed=5, start=1000)
    day = prices["date"].iloc[320]
    past = agent.assess(decision(), company(prices, index), as_of=day)
    cut = agent.assess(decision(), company(prices[prices["date"] <= day],
                                           index[index["date"] <= day]), as_of=day)

    assert past.price_date == day
    assert past.stop_loss == cut.stop_loss
    assert past.risk_score == cut.risk_score
    assert past.market == cut.market
    assert past.position_pct == cut.position_pct


# --- output ------------------------------------------------------------------

def test_output_shape_and_explanation(agent):
    result = agent.assess(decision(), company(walk(daily=0.03), walk(seed=2, daily=0.01)))

    assert result.measures.columns.tolist() == MEASURE_COLUMNS
    assert result.sizing.columns.tolist() == SIZING_COLUMNS
    assert result.measures["weight"].sum() == pytest.approx(1.0)
    assert 0 <= result.risk_score <= 100
    text = " ".join(result.explanation)
    for words in ("Average True Range", "Stop-loss: PKR", "Market (KSE100)", "Position size"):
        assert words in text
    assert result.ticker in result.summary
    assert result.position_pct <= config.RISK_MAX_POSITION
    assert result.max_loss_pct <= config.RISK_PER_TRADE + 0.01


@pytest.mark.parametrize("score, level", [
    (None, "UNKNOWN"), (0, "LOW"), (32.9, "LOW"), (33, "MEDIUM"), (66.9, "MEDIUM"),
    (67, "HIGH"), (100, "HIGH")])
def test_risk_levels(score, level):
    assert level_of(score) == level


def test_risk_settings_are_consistent():
    assert sum(w for w, _, _ in config.RISK_MEASURES.values()) == pytest.approx(1.0)
    assert all(low < high for _, low, high in config.RISK_MEASURES.values())
    assert set(config.RISK_LEVEL_FACTORS) == {"LOW", "MEDIUM", "HIGH"}
    assert set(config.RISK_MARKET_FACTORS) == {"calm", "nervous", "stressed", "unknown"}
    for factors in (config.RISK_LEVEL_FACTORS, config.RISK_MARKET_FACTORS):
        assert all(0 < factor <= 1 for factor in factors.values())
