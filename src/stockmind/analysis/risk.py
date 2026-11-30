"""Risk measures calculated from daily prices (used by Agent 6).

All functions take prices oldest first and return None when there is not
enough data, never a guess. Definitions:

    ATR           average true range (Wilder). A day's true range is the
                  largest of high - low, |high - previous close| and
                  |low - previous close|, so overnight gaps count.
    volatility    standard deviation of daily returns x sqrt(250), in %
    VaR 95%       one-day loss that was exceeded on 5% of days (historical)
    max drawdown  worst fall from an earlier peak, in % (positive number)
    beta          how strongly the share moves with the market index:
                  covariance of the returns / variance of the index returns
"""

import math

import numpy as np
import pandas as pd

from stockmind import config


TRADING_DAYS_PER_YEAR = 250


def true_range(prices: pd.DataFrame) -> pd.Series:
    """The first day has no previous close: its range is high - low."""
    previous = prices["close"].shift()
    return pd.concat([
        prices["high"] - prices["low"],
        (prices["high"] - previous).abs(),
        (prices["low"] - previous).abs(),
    ], axis=1).max(axis=1)


def atr(prices: pd.DataFrame, window: int = config.RISK_ATR_WINDOW) -> pd.Series:
    """Wilder's average true range: the first value is the plain average of
    the first `window` true ranges, then
    ATR = (previous ATR x (window - 1) + true range) / window."""
    ranges = true_range(prices).to_numpy(dtype=float)
    values = np.full(len(ranges), np.nan)
    if len(ranges) >= window:
        values[window - 1] = ranges[:window].mean()
        for i in range(window, len(ranges)):
            values[i] = (values[i - 1] * (window - 1) + ranges[i]) / window
    return pd.Series(values, index=prices.index)


def since_last_break(
    prices: pd.DataFrame, limit: float = config.RISK_MAX_DAILY_MOVE
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """
    The prices from the last one-day move above `limit` on, and its date.

    PSX's daily limit makes such a move impossible in normal trading, so it
    is a split or similar event and earlier prices are not comparable.
    """
    moves = prices["close"].pct_change(fill_method=None).abs()
    breaks = moves.index[moves > limit]
    if len(breaks) == 0:
        return prices, None
    return (prices.loc[breaks[-1]:].reset_index(drop=True),
            pd.Timestamp(prices.at[breaks[-1], "date"]))


def volatility(close: pd.Series) -> float | None:
    returns = close.pct_change(fill_method=None).dropna()
    if len(returns) < 2:
        return None
    return float(returns.std() * math.sqrt(TRADING_DAYS_PER_YEAR) * 100)


def value_at_risk(close: pd.Series, level: float = 0.95) -> float | None:
    returns = close.pct_change(fill_method=None).dropna()
    if len(returns) < 2:
        return None
    return float(max(0.0, -returns.quantile(1 - level)) * 100)


def max_drawdown(close: pd.Series) -> float | None:
    if len(close) < 2:
        return None
    return float(-(close / close.cummax() - 1).min() * 100)


def beta(prices: pd.DataFrame, index: pd.DataFrame, minimum: int) -> float | None:
    """Beta over the days both have a price. Needs `minimum` returns."""
    if prices.empty or index.empty:
        return None
    both = (prices[["date", "close"]]
            .merge(index[["date", "close"]], on="date", suffixes=("", "_index"))
            .sort_values("date"))
    returns = both[["close", "close_index"]].pct_change(fill_method=None).dropna()
    if len(returns) < minimum:
        return None
    variance = returns["close_index"].var()
    if not variance > 0:
        return None
    return float(returns["close"].cov(returns["close_index"]) / variance)


def scale(value: float, low: float, high: float) -> float:
    """0 at `low` or below, 100 at `high` or above, linear in between."""
    return min(100.0, max(0.0, 100 * (value - low) / (high - low)))


def market_state(index: pd.DataFrame) -> dict:
    """
    "calm", "nervous" or "stressed" from the market index's recent swings
    and its fall from the one-year high ("unknown" without enough data).

    Returns {"state", "volatility", "drawdown", "as_of"}.
    """
    unknown = {"state": "unknown", "volatility": None, "drawdown": None, "as_of": None}
    if index.empty or len(index) < config.RISK_MIN_DAYS:
        return unknown
    close = index["close"].tail(config.RISK_LOOKBACK_DAYS)
    recent = volatility(close.tail(config.RISK_MARKET_VOL_DAYS + 1))
    fall = float((1 - close.iloc[-1] / close.max()) * 100)
    if recent is None or math.isnan(recent) or math.isnan(fall):
        return unknown

    def reached(levels: tuple[float, float]) -> bool:
        return recent >= levels[0] or fall >= levels[1]

    state = ("stressed" if reached(config.RISK_MARKET_STRESSED)
             else "nervous" if reached(config.RISK_MARKET_NERVOUS) else "calm")
    return {"state": state, "volatility": round(recent, 1), "drawdown": round(fall, 1),
            "as_of": pd.Timestamp(index["date"].iloc[-1])}
