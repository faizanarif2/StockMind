"""Agent 6 - Risk Management Agent.

Checks Agent 5's decision from a risk perspective before it is shown to the
user: how risky is this share, where should a holder get out (stop-loss),
and how much of the capital may go into it (position size)? It answers "if
you follow this decision, how do you limit the damage if it is wrong?".

It never changes Agent 5's BUY / HOLD / SELL or its confidence. It adds
limits and warnings, and may advise against acting on a BUY. Like Agents
2-5 it fetches nothing: it uses Agent 1's prices and market index.

How it works
------------
1. Prices are adjusted for bonus issues and cut at the last one-day move PSX
   trading cannot produce (an unadjusted split). Measures use finished
   sessions only; today's unfinished price is used as the entry price.

2. Risk score (0-100) = weighted average of ATR, volatility, maximum
   drawdown, value at risk and beta, each scaled by config.RISK_MEASURES.
   LOW / MEDIUM / HIGH is relative to PSX shares. With too little data the
   level is UNKNOWN and no new position is advised.

3. Stop-loss = price - config.RISK_STOP_ATR x ATR, with the higher of
   today's and the year's median ATR. For a HOLD it protects an existing
   holding. A SELL has none: the advice is to get out.

4. Market state (calm / nervous / stressed) from the KSE-100.

5. Position size for a BUY, in % of the capital:
       risk per trade / stop distance      (a volatile share, whose stop is
                                            further away, gets less)
       x risk-level factor x market factor x confidence factor
       capped at the maximum position (and, if the capital in PKR is given,
       at a share of the daily trading, so it can be sold again)

6. Verdict:
       BUY   approved     no reduction needed
             reduced      a factor or cap made the position smaller
             not advised  confidence too low, risk unknown, or old prices
       HOLD  no new position
       SELL  exit, or review when the confidence is too low to act on

A stop-loss limits a loss but does not guarantee it: if the price opens
lower or is locked at PSX's daily limit, the sale happens at a lower price.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from stockmind import config
from stockmind.agents.data_collection import CompanyData
from stockmind.agents.decision_making import Decision
from stockmind.analysis import risk
from stockmind.analysis.price_adjustments import adjust_for_bonus
from stockmind.analysis.scoring import BUY, HOLD, SELL
from stockmind.data.market_clock import MarketClock


LOW, MEDIUM, HIGH, UNKNOWN = "LOW", "MEDIUM", "HIGH", "UNKNOWN"
APPROVED, REDUCED, NOT_ADVISED = "approved", "reduced", "not advised"
NO_NEW_POSITION, EXIT, REVIEW = "no new position", "exit", "review"

# measure -> (label, unit, what it means)
MEASURE_LABELS: dict[str, tuple[str, str, str]] = {
    "atr_pct": ("Average True Range", "%", "typical daily move, in % of the price"),
    "volatility": ("Volatility", "%", "yearly size of the price swings"),
    "max_drawdown": ("Maximum drawdown", "%", "worst fall from a peak in the last year"),
    "var_95": ("Value at Risk (95%, 1 day)", "%", "daily loss exceeded on 1 day in 20"),
    "beta": ("Beta vs KSE-100", "x", "how strongly it moves with the market"),
}

MEASURE_COLUMNS = ["measure", "label", "value", "unit", "score", "weight",
                   "level", "comment"]
SIZING_COLUMNS = ["step", "factor", "position_pct", "comment"]


@dataclass
class RiskAssessment:
    """Agent 6's result for one ticker."""

    ticker: str
    signal: str                   # Agent 5's signal, unchanged
    confidence: float             # Agent 5's confidence, unchanged
    verdict: str                  # see the module docstring
    risk_level: str               # "LOW", "MEDIUM", "HIGH" or "UNKNOWN"
    risk_score: float | None      # 0 (low risk) to 100 (high risk)
    price: float | None           # latest price (PKR)
    price_date: pd.Timestamp | None
    stop_loss: float | None       # PKR; None for a SELL or without enough data
    stop_distance_pct: float | None
    atr: float | None             # PKR, the ATR the stop is based on
    position_pct: float           # suggested new position, % of the capital
    max_loss_pct: float           # % of the capital lost if the stop is reached
    capital: float | None         # PKR, if given
    shares: int | None            # number of shares, if the capital is given
    position_value: float | None  # PKR, if the capital is given
    market: dict                  # state, volatility, drawdown, as_of
    liquidity: float | None       # average daily traded value, PKR
    measures: pd.DataFrame        # one row per risk measure, see MEASURE_COLUMNS
    sizing: pd.DataFrame          # how the position size was reached
    period: str | None            # prices used
    decision: Decision            # Agent 5's result
    summary: str                  # plain-English overview
    risk_warnings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # with Agent 5's own

    @property
    def explanation(self) -> list[str]:
        """Sentences for the report: measures, stop-loss, market, sizing."""
        parts = [comment for comment in self.measures["comment"] if comment]
        if self.stop_loss is not None:
            parts.append(
                f"Stop-loss: PKR {self.stop_loss:,.2f}, {self.stop_distance_pct:.1f}% "
                f"below the price of PKR {self.price:,.2f} "
                f"({config.RISK_STOP_ATR:g} x ATR of PKR {self.atr:,.2f}).")
        if self.market["state"] != "unknown":
            parts.append(
                f"Market ({config.MARKET_INDEX}): {self.market['state']}; recent "
                f"volatility {self.market['volatility']:.1f}%, "
                f"{self.market['drawdown']:.1f}% below its one-year high.")
        return parts + [comment for comment in self.sizing["comment"] if comment]


def level_of(score: float | None) -> str:
    if score is None:
        return UNKNOWN
    if score >= config.RISK_LEVEL_HIGH:
        return HIGH
    return MEDIUM if score >= config.RISK_LEVEL_MEDIUM else LOW


def confidence_factor(confidence: float) -> float:
    """Share of the full size a decision of this confidence may get."""
    return min(1.0, confidence / config.RISK_FULL_CONFIDENCE)


class RiskManagementAgent:
    """Add a risk level, stop-loss and position size to Agent 5's decision."""

    name = "Risk Management Agent"

    def __init__(
        self,
        risk_per_trade: float = config.RISK_PER_TRADE,
        max_position: float = config.RISK_MAX_POSITION,
        clock: MarketClock | None = None,
    ) -> None:
        """
        Args:
            risk_per_trade: % of the capital to lose at most at the stop.
            max_position: Largest position in one company, % of the capital.
            clock: Tells whether the latest session has finished.
        """
        if not 0 < risk_per_trade <= 100 or not 0 < max_position <= 100:
            raise ValueError("risk_per_trade and max_position must be above 0 "
                             "and at most 100 (%)")
        self.risk_per_trade = risk_per_trade
        self.max_position = max_position
        self._clock = clock or MarketClock()

    def assess(
        self,
        decision: Decision,
        data: CompanyData,
        capital: float | None = None,
        as_of: datetime | None = None,
    ) -> RiskAssessment:
        """
        Assess one decision.

        Args:
            decision: Agent 5's result.
            data: Agent 1's output for the same company.
            capital: The user's total capital in PKR, to get a number of
                shares. Without it sizes are in % only.
            as_of: For backtests: use only prices up to this date (the
                decision must have been made from the same data).

        Never raises for missing data: the risk is then UNKNOWN, no new
        position is advised and a warning says why.
        """
        if decision.ticker != data.ticker:
            raise ValueError(f"the decision is for {decision.ticker} but the data "
                             f"is for {data.ticker}")
        if capital is not None and not (math.isfinite(capital) and capital > 0):
            raise ValueError("capital must be a positive amount in PKR")

        ticker = data.ticker
        warnings: list[str] = []
        latest, finished, adjust_warnings = self._prices(data, as_of)
        warnings += [f"{ticker}: {warning}" for warning in adjust_warnings]
        index = self._finished(data.market_index, as_of)
        market = risk.market_state(index)
        if market["state"] == "unknown":
            warnings.append(f"{ticker}: no {config.MARKET_INDEX} history, so the state "
                            "of the market is unknown; the position is reduced as a "
                            "precaution.")

        price = float(latest["close"]) if latest is not None else None
        price_date = pd.Timestamp(latest["date"]) if latest is not None else None
        stale = False
        if price is None:
            warnings.append(f"{ticker}: no price data, so the risk cannot be assessed.")
        else:
            now = pd.Timestamp(as_of) if as_of is not None else self._now()
            stale = now - price_date > config.RISK_MAX_DATA_AGE
            if stale:
                warnings.append(f"{ticker}: the latest price is from "
                                f"{price_date:%Y-%m-%d}, too old to act on.")

        measures, atr = self._measure(finished, index)
        score, coverage = self._risk_score(measures)
        level = level_of(score)
        if price is not None:
            if level == UNKNOWN:
                warnings.append(
                    f"{ticker}: only {len(finished)} usable trading days; at least "
                    f"{config.RISK_MIN_DAYS} are needed to assess the risk.")
            elif coverage < 0.999:
                missing = ", ".join(measures.loc[measures["score"].isna(), "label"])
                warnings.append(f"{ticker}: not available: {missing}; the risk score "
                                "rests on the other measures.")

        stop, distance = None, None
        if price and atr is not None and decision.signal != SELL:
            stop = round(price - config.RISK_STOP_ATR * atr, 2)
            if stop > 0:
                distance = (1 - stop / price) * 100
            else:
                stop = None
                warnings.append(f"{ticker}: the price swings are too large for a "
                                "meaningful stop-loss.")

        liquidity = self._liquidity(finished)
        blocked = self._blocked(decision, level, stop, stale)
        verdict, sizing, position = self._size(
            decision, level, distance, market, blocked, capital, liquidity)

        shares = value = None
        if capital is not None:
            shares, value = 0, 0.0
            if position > 0:
                shares = math.floor(capital * position / 100 / price)
                value = round(shares * price, 2)
                if shares == 0:
                    verdict, position = NOT_ADVISED, 0.0
                    warnings.append(f"{ticker}: the suggested amount is less than the "
                                    f"price of one share (PKR {price:,.2f}).")
                else:
                    position = value / capital * 100

        if level == HIGH:
            warnings.append(f"{ticker}: HIGH RISK: this share swings more than most PSX "
                            f"shares (risk score {score:.0f}/100).")
        if market["state"] in ("nervous", "stressed"):
            warnings.append(f"{ticker}: the market is {market['state']} "
                            f"({config.MARKET_INDEX} {market['drawdown']:.1f}% below its "
                            f"one-year high, volatility {market['volatility']:.1f}%).")
        if blocked and decision.signal == BUY:
            warnings.append(f"{ticker}: the BUY is not advised: {blocked}.")

        result = RiskAssessment(
            ticker=ticker,
            signal=decision.signal,
            confidence=decision.confidence,
            verdict=verdict,
            risk_level=level,
            risk_score=round(score, 1) if score is not None else None,
            price=price,
            price_date=price_date,
            stop_loss=stop,
            stop_distance_pct=round(distance, 2) if distance is not None else None,
            atr=round(atr, 3) if atr is not None else None,
            position_pct=round(position, 2),
            max_loss_pct=round(position * (distance or 0) / 100, 2),
            capital=capital,
            shares=shares,
            position_value=value,
            market=market,
            liquidity=liquidity,
            measures=measures,
            sizing=sizing,
            period=(f"daily prices to {finished['date'].iloc[-1]:%Y-%m-%d}"
                    if not finished.empty else None),
            decision=decision,
            summary="",
            risk_warnings=list(dict.fromkeys(warnings)),
            warnings=list(dict.fromkeys(warnings + decision.warnings)),
        )
        result.summary = self._summarise(result)
        return result

    # -- prices --------------------------------------------------------

    def _now(self) -> pd.Timestamp:
        return pd.Timestamp(datetime.now(ZoneInfo(config.MARKET_TIMEZONE))).tz_localize(None)

    def _finished(self, prices: pd.DataFrame, as_of: datetime | None) -> pd.DataFrame:
        """Sorted rows of finished sessions (up to `as_of`, for backtests)."""
        if prices.empty or "close" not in prices.columns:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        rows = prices.sort_values("date")
        if as_of is not None:
            rows = rows[rows["date"] <= pd.Timestamp(as_of)]
        else:
            rows = rows[[self._clock.day_is_final(pd.Timestamp(day).date())
                         for day in rows["date"]]]
        return rows.reset_index(drop=True)

    def _prices(
        self, data: CompanyData, as_of: datetime | None
    ) -> tuple[pd.Series | None, pd.DataFrame, list[str]]:
        """(latest row, comparable finished sessions, warnings)."""
        if data.prices.empty or "close" not in data.prices.columns:
            return None, self._finished(data.prices, as_of), []
        prices = data.prices.sort_values("date").reset_index(drop=True)
        if as_of is not None:
            prices = prices[prices["date"] <= pd.Timestamp(as_of)]
        if prices.empty:
            return None, self._finished(prices, as_of), []

        prices, _, warnings = adjust_for_bonus(prices, data.payouts)
        prices, broken = risk.since_last_break(prices)
        # A break older than the measuring period changes nothing.
        if broken is not None and len(prices) < config.RISK_LOOKBACK_DAYS:
            warnings.append(
                f"a one-day move of more than {config.RISK_MAX_DAILY_MOVE:.0%} on "
                f"{broken:%Y-%m-%d} looks like a share split or similar; earlier "
                "prices are not used.")
        return prices.iloc[-1], self._finished(prices, as_of), warnings

    @staticmethod
    def _liquidity(prices: pd.DataFrame) -> float | None:
        recent = prices.tail(config.RISK_LIQUIDITY_DAYS)
        if recent.empty or "volume" not in recent.columns:
            return None
        value = float((recent["close"] * recent["volume"]).mean())
        return value if math.isfinite(value) else None

    # -- risk ----------------------------------------------------------

    @staticmethod
    def _measure(
        prices: pd.DataFrame, index: pd.DataFrame
    ) -> tuple[pd.DataFrame, float | None]:
        """(table of risk measures, the ATR in PKR for the stop-loss)."""
        values: dict[str, float | None] = dict.fromkeys(config.RISK_MEASURES)
        atr = None
        if len(prices) >= config.RISK_MIN_DAYS:
            # ATR% of each day; a calm spell must not understate the risk.
            daily = (risk.atr(prices) / prices["close"]).tail(config.RISK_LOOKBACK_DAYS)
            share = max(float(daily.iloc[-1]), float(daily.median()))
            year = prices.tail(config.RISK_LOOKBACK_DAYS + 1)
            values = {
                "atr_pct": share * 100,
                "volatility": risk.volatility(year["close"]),
                "max_drawdown": risk.max_drawdown(year["close"]),
                "var_95": risk.value_at_risk(year["close"]),
                "beta": risk.beta(year, index, config.RISK_MIN_DAYS - 1),
            }
            if math.isfinite(share):
                atr = share * float(prices["close"].iloc[-1])

        rows = []
        for name, (weight, low, high) in config.RISK_MEASURES.items():
            label, unit, meaning = MEASURE_LABELS[name]
            value = values[name]
            row = {"measure": name, "label": label, "unit": unit, "weight": weight,
                   "value": None, "score": None, "level": UNKNOWN,
                   "comment": f"{label}: not available."}
            if value is not None and math.isfinite(value):
                score = risk.scale(value, low, high)
                shown = f"{value:.2f}" if unit == "x" else f"{value:.1f}%"
                row.update(value=round(value, 3), score=round(score, 1),
                           level=level_of(score),
                           comment=f"{label}: {shown} ({meaning}): "
                                   f"{level_of(score).lower()} for a PSX share.")
            rows.append(row)
        return pd.DataFrame(rows, columns=MEASURE_COLUMNS), atr

    @staticmethod
    def _risk_score(measures: pd.DataFrame) -> tuple[float | None, float]:
        """(risk score or None, share of the weight that could be measured)."""
        known = measures[measures["score"].notna()]
        weight = float(known["weight"].sum())
        coverage = weight / float(measures["weight"].sum())
        if coverage < config.RISK_MIN_COVERAGE:
            return None, coverage
        return float((known["score"].astype(float) * known["weight"]).sum() / weight), coverage

    # -- position ------------------------------------------------------

    @staticmethod
    def _blocked(decision: Decision, level: str, stop: float | None,
                 stale: bool) -> str | None:
        """Why a decision should not be acted on, or None."""
        if stale:
            return "the latest price is too old"
        if level == UNKNOWN:
            return "the risk cannot be assessed"
        if decision.signal == BUY and stop is None:
            return "no stop-loss can be set"
        if decision.confidence < config.RISK_MIN_CONFIDENCE:
            return (f"the decision's confidence of {decision.confidence:.0f}% is below "
                    f"the minimum of {config.RISK_MIN_CONFIDENCE:.0f}%")
        return None

    def _size(
        self, decision: Decision, level: str, distance: float | None, market: dict,
        blocked: str | None, capital: float | None, liquidity: float | None,
    ) -> tuple[str, pd.DataFrame, float]:
        """(verdict, sizing steps, position in % of the capital)."""
        nothing = pd.DataFrame(columns=SIZING_COLUMNS)
        if decision.signal == HOLD:
            return NO_NEW_POSITION, nothing, 0.0
        if decision.signal == SELL:
            weak = decision.confidence < config.RISK_MIN_CONFIDENCE
            return (REVIEW if weak else EXIT), nothing, 0.0
        if blocked:
            return NOT_ADVISED, nothing, 0.0

        rows = []
        size = self.risk_per_trade / distance * 100

        def step(name: str, factor: float | None, comment: str) -> None:
            rows.append({"step": name, "factor": factor,
                         "position_pct": round(size, 2), "comment": comment})

        step("volatility", None,
             f"Position size: losing at most {self.risk_per_trade:g}% of the capital at "
             f"a stop {distance:.1f}% away allows {size:.1f}% of the capital.")
        reduced = False
        for name, factor, reason in (
            ("risk level", config.RISK_LEVEL_FACTORS[level], f"{level} risk"),
            ("market", config.RISK_MARKET_FACTORS[market["state"]],
             f"the market is {market['state']}"),
            ("confidence", confidence_factor(decision.confidence),
             f"the decision's confidence is {decision.confidence:.0f}%"),
        ):
            size *= factor
            if factor < 1:
                reduced = True
                step(name, round(factor, 3),
                     f"x {factor:.2f} because {reason}: {size:.1f}%."
                     if name != "risk level" else
                     f"x {factor:.2f} for {reason}: {size:.1f}%.")
        if size > self.max_position:
            size, reduced = self.max_position, True
            step("maximum", None, f"Capped at {size:g}% in one company.")
        if capital is not None and liquidity:
            limit = config.RISK_MAX_SHARE_OF_VOLUME * liquidity / capital * 100
            if size > limit:
                size, reduced = limit, True
                step("liquidity", None,
                     f"Capped at {config.RISK_MAX_SHARE_OF_VOLUME:.0%} of an average "
                     f"day's trading (PKR {liquidity:,.0f}): {size:.2f}%.")
        return (REDUCED if reduced else APPROVED,
                pd.DataFrame(rows, columns=SIZING_COLUMNS), size)

    # -- text ----------------------------------------------------------

    @staticmethod
    def _summarise(result: RiskAssessment) -> str:
        parts = [f"{result.ticker}: {result.signal} with {result.confidence:.0f}% "
                 "confidence."]
        if result.risk_score is not None:
            parts.append(f"Risk is {result.risk_level} ({result.risk_score:.0f}/100).")
        else:
            parts.append("The risk cannot be assessed.")
        stop = (f"PKR {result.stop_loss:,.2f} ({result.stop_distance_pct:.1f}% below "
                "the price)" if result.stop_loss is not None else None)

        if result.verdict in (APPROVED, REDUCED):
            size = f"{result.position_pct:.1f}% of the capital"
            if result.shares is not None:
                size += f" ({result.shares:,} shares, PKR {result.position_value:,.0f})"
            word = "reduced position" if result.verdict == REDUCED else "position"
            parts.append(f"Suggested {word}: at most {size}, with a stop-loss at {stop}; "
                         f"about {result.max_loss_pct:.2f}% of the capital is lost if "
                         "it is reached.")
        elif result.verdict == NOT_ADVISED:
            parts.append("A new position is not advised.")
        elif result.verdict == NO_NEW_POSITION:
            parts.append("No new position."
                         + (f" For an existing holding, a stop-loss at {stop}."
                            if stop else ""))
        elif result.verdict == EXIT:
            parts.append("Do not buy; an existing holding should be sold.")
        else:
            parts.append("Do not buy; the SELL is too uncertain to act on, so review "
                         "an existing holding.")
        return " ".join(parts)
