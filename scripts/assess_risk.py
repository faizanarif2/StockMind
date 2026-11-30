"""Run the Risk Management Agent (Agent 6) from the command line.

Usage:
    python scripts/assess_risk.py                   # the Stage 0 selection
    python scripts/assess_risk.py OGDC MEBL         # selected tickers
    python scripts/assess_risk.py --capital 500000  # number of shares, too
    python scripts/assess_risk.py --force           # ignore the cache, fetch live

Runs the whole pipeline: Agents 1-5 for each company, then Agent 6 adds the
risk level, stop-loss and position size to Agent 5's decision.
"""

import argparse
import logging
import sys
from pathlib import Path


# Make the src/ directory importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stockmind.agents.data_collection import DataCollectionAgent, DataUnavailableError
from stockmind.agents.decision_making import DecisionMakingAgent
from stockmind.agents.risk_management import RiskManagementAgent
from stockmind.agents.stock_selection import StockSelectionAgent
from stockmind.data.tickers import UnsupportedTickerError


def positive(text: str) -> float:
    value = float(text.replace(",", ""))
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive amount in PKR")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tickers", nargs="*")
    parser.add_argument("--capital", type=positive,
                        help="your total capital in PKR, to get a number of shares")
    parser.add_argument("--force", action="store_true",
                        help="ignore cached responses and fetch live")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    selection = StockSelectionAgent().current(force_refresh=args.force)
    tickers = args.tickers or selection.selected
    collector = DataCollectionAgent(universe=selection.universe)
    if not args.tickers:
        print(selection.summary)
        for warning in selection.warnings:
            print(f"WARNING: {warning}")
    decider, manager = DecisionMakingAgent(), RiskManagementAgent()

    for ticker in tickers:
        data = collector.collect(ticker, force_refresh=args.force)
        result = manager.assess(decider.decide(data), data, capital=args.capital)

        print(f"\n{result.ticker}: {result.signal} ({result.confidence:.0f}% confidence)"
              f" -> {result.verdict.upper()}, {result.risk_level} risk")
        print(f"  {result.summary}")
        for sentence in result.explanation:
            print(f"  - {sentence}")
        # Data warnings (e.g. an unfinished session) and Agent 6's own.
        # Agents 2-5's are shown by scripts/decide.py.
        for warning in dict.fromkeys(data.warnings + result.risk_warnings):
            print(f"  WARNING: {warning}")


if __name__ == "__main__":
    try:
        main()
    except (DataUnavailableError, UnsupportedTickerError) as exc:
        raise SystemExit(f"Error: {exc}")
