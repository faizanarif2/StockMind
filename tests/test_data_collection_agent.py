"""Tests for the Data Collection Agent.

Every source is replaced with a fake function and the cache lives in a
temporary folder, so these tests run offline and never touch ~/.stockmind.
"""

from datetime import timedelta

import pandas as pd
import pytest
from psxdata.exceptions import PSXConnectionError

from stockmind import config
from stockmind.agents import data_collection
from stockmind.agents.data_collection import (
    DataCollectionAgent,
    DataUnavailableError,
)
from stockmind.data import market, news
from stockmind.data.cache import ResponseCache
from stockmind.data.tickers import UnsupportedTickerError, resolve_ticker


PRICES = pd.DataFrame(
    {"date": pd.to_datetime(["2026-10-29", "2026-10-30"]),
     "open": [10.0, 11.0], "high": [11.0, 12.0], "low": [9.0, 10.0],
     "close": [10.5, 11.5], "volume": [100, 200]}
)
LISTING = pd.DataFrame({
    "symbol": ["OGDC", "MARI", "PPL", "MEBL"],
    "name": ["OGDC", "Mari", "PPL", "Meezan"],
    "sector": ["E&P", "E&P", "E&P", "BANKS"],
    "market_cap_m": [1_300_000.0, 160_000.0, 150_000.0, 955_000.0],
    "price": [306.0, 631.0, 214.0, 528.0],
    "pe_ratio": [5.4, 8.1, 6.1, 9.9],
    "dividend_yield": [3.8, 4.0, 4.2, 5.5],
})
PAYOUTS = pd.DataFrame(
    {"announced_at": pd.to_datetime(["2026-09-08"]), "details": ["60% (F) (D)"],
     "cash_dividend_pct": [60.0]}
)


def news_rows(*rows):
    """News items from (id, time, kind, title) tuples."""
    return pd.DataFrame([{
        "article_id": article_id, "published_at": pd.Timestamp(when), "kind": kind,
        "relevance": "company" if kind == "announcement" else None,
        "category": "operations" if kind == "announcement" else None,
        "informative": True, "title": title, "summary": None,
        "source": "PSX" if kind == "announcement" else "Dawn", "url": None,
    } for article_id, when, kind, title in rows], columns=news.NEWS_COLUMNS)


LATEST_ANNOUNCEMENTS = news_rows(("psx-2", "2026-11-20 10:00", "announcement",
                                  "Gas discovery at new well"))
ANNOUNCEMENT_HISTORY = news_rows(
    ("psx-1", "2024-05-01 09:00", "announcement", "Agreement signed for new block"),
    ("psx-2", "2026-11-20 10:00", "announcement", "Gas discovery at new well"),
)
FEED_ITEMS = news_rows(
    ("rss-1", "2026-11-24 09:00", "article", "OGDC profit rises 50pc"),
    ("rss-2", "2026-11-24 18:00", "article", "KSE-100 gains 1,000 points"),
    ("rss-3", "2026-11-24 12:00", "article", "Cricket team wins final"),
)
TRIBUNE = "https://tribune.com.pk/story/{}/{}"
# Press archive: one story also in the feed (rss-4 has the same address),
# one cement story, and one that is about cricket.
FEED_ITEMS = pd.concat([FEED_ITEMS, news_rows(
    ("rss-4", "2026-11-23 20:00", "article", "OGDC wins exploration block"),
).assign(url=TRIBUNE.format(5, "ogdc-wins-block"))], ignore_index=True)
ARCHIVE_ITEMS = news_rows(
    ("archive-1", "2026-11-23 23:59:59", "article", "Ogdc wins block"),
    ("archive-2", "2026-03-02 23:59:59", "article", "Ogdc plans partnerships in libya"),
    ("archive-3", "2026-03-01 23:59:59", "article", "Bethell looks to cement place"),
).assign(url=[TRIBUNE.format(5, "ogdc-wins-block"), TRIBUNE.format(2, "ogdc-plans"),
              TRIBUNE.format(1, "bethell")], source="Express Tribune")
INDEX = pd.DataFrame({
    "date": pd.to_datetime(["2026-11-19", "2026-11-20"]),
    "open": [100.0, 101.0], "high": [102.0, 103.0], "low": [99.0, 100.0],
    "close": [101.0, 102.0], "volume": [1000, 1000],
})
NEWS_FAKES = {
    "announcements": ("fetch_announcements", LATEST_ANNOUNCEMENTS),
    "announcement_history": ("fetch_announcement_history", ANNOUNCEMENT_HISTORY),
    "news_feeds": ("fetch_feeds", {"items": FEED_ITEMS, "failed": []}),
    "press_archive": ("fetch_press_archive", ARCHIVE_ITEMS),
    "press_latest": ("fetch_press_latest", ARCHIVE_ITEMS.iloc[:1]),
}


@pytest.fixture
def calls(monkeypatch):
    """Replace every source with a fake that counts how often it is called."""
    calls = {name: 0 for name in data_collection.SOURCES}

    def fake(name, value):
        def fetch(ticker):
            calls[name] += 1
            return value
        return fetch

    fakes = {
        "prices": {"prices": PRICES, "price_issues": PRICES.iloc[0:0]},
        "company_page": {"profile": {"name": "Test Co",
                                     "equity": {"face_value": 10.0}},
                         "financials": pd.DataFrame(),
                         "ratios": pd.DataFrame()},
        "payouts": PAYOUTS,
        "income_statement": pd.DataFrame({"metric": ["net_income"]}),
        "balance_sheet": pd.DataFrame({"metric": ["shareholders_equity"]}),
        "dividend_history": pd.DataFrame({"cash_per_share": [6.0]}),
    }
    for name, (_, fallback) in data_collection.SOURCES.items():
        monkeypatch.setitem(data_collection.SOURCES, name,
                            (fake(name, fakes[name]), fallback))

    # By default OGDC is alone in its sector, so no peers are fetched.
    monkeypatch.setattr(market, "fetch_market_listing", lambda: LISTING.iloc[:1])

    for source, (function, value) in NEWS_FAKES.items():
        calls[source] = 0

        def fetch(*args, source=source, value=value):
            calls[source] += 1
            return value
        monkeypatch.setattr(news, function, fetch)

    calls["market_index"] = 0

    def fetch_index(symbol):
        assert symbol == config.MARKET_INDEX
        calls["market_index"] += 1
        return INDEX
    monkeypatch.setattr(data_collection, "_fetch_market_index", fetch_index)
    return calls


@pytest.fixture
def agent(tmp_path):
    return DataCollectionAgent(cache=ResponseCache(tmp_path))


def _break_source(monkeypatch, name):
    """Make one source fail as if PSX were unreachable."""
    def offline(ticker):
        raise PSXConnectionError("PSX unreachable")
    fallback = data_collection.SOURCES[name][1]
    monkeypatch.setitem(data_collection.SOURCES, name, (offline, fallback))


def test_collect_returns_every_dataset(calls, agent):
    data = agent.collect("ogdc")

    assert data.ticker == "OGDC"
    assert len(data.prices) == 2
    assert data.profile["name"] == "Test Co"
    assert not data.income_statement.empty
    assert not data.balance_sheet.empty
    assert data.dividend_history["cash_per_share"].item() == 6.0
    # 60% of a Rs 10 face value
    assert data.payouts["cash_dividend_per_share"].item() == 6.0
    assert set(data.fetched_at) == (set(data_collection.SOURCES) | set(NEWS_FAKES)
                                    | {"market_index"})
    assert data.market_index["close"].tolist() == [101.0, 102.0]
    assert data.warnings == []


def test_second_request_is_served_from_cache(calls, agent):
    agent.collect("OGDC")
    agent.collect("OGDC")

    assert all(count == 1 for count in calls.values())


def test_force_refresh_fetches_again(calls, agent):
    agent.collect("OGDC")
    agent.collect("OGDC", force_refresh=True)

    assert all(count == 2 for count in calls.values())


def test_expired_entries_are_fetched_again(calls, agent, monkeypatch):
    monkeypatch.setitem(config.CACHE_MAX_AGE, "prices", timedelta(0))

    agent.collect("OGDC")
    agent.collect("OGDC")

    assert calls["prices"] == 2
    assert calls["balance_sheet"] == 1


def test_source_failure_uses_previous_response(calls, agent, monkeypatch):
    agent.collect("OGDC")
    monkeypatch.setitem(config.CACHE_MAX_AGE, "prices", timedelta(0))
    _break_source(monkeypatch, "prices")

    data = agent.collect("OGDC")

    assert len(data.prices) == 2
    assert any("OGDC:prices: source unavailable" in w for w in data.warnings)


def test_optional_source_failure_returns_empty_with_warning(calls, agent, monkeypatch):
    _break_source(monkeypatch, "balance_sheet")

    data = agent.collect("OGDC")

    assert data.balance_sheet.empty
    assert len(data.prices) == 2
    assert any("balance_sheet unavailable" in w for w in data.warnings)


def test_missing_prices_raise(calls, agent, monkeypatch):
    _break_source(monkeypatch, "prices")

    with pytest.raises(DataUnavailableError):
        agent.collect("OGDC")


def test_sector_peers_are_collected(calls, agent, monkeypatch):
    monkeypatch.setattr(market, "fetch_market_listing", lambda: LISTING)

    data = agent.collect("OGDC")

    assert data.peers.sector == "E&P"
    assert data.peers.tickers == ["MARI", "PPL"]  # largest first, no banks
    assert list(data.peers.market["symbol"]) == ["MARI", "PPL"]
    assert set(data.peers.balance_sheet["ticker"]) == {"MARI", "PPL"}
    assert set(data.peers.income_statement["ticker"]) == {"MARI", "PPL"}
    # OGDC + 2 peers each need an income statement.
    assert calls["income_statement"] == 3


def test_peer_statements_share_the_cache(calls, agent, monkeypatch):
    monkeypatch.setattr(market, "fetch_market_listing", lambda: LISTING)

    agent.collect("OGDC")
    agent.collect("OGDC")

    assert calls["income_statement"] == 3  # nothing fetched the second time


def test_missing_market_listing_gives_no_peers_but_still_works(calls, agent, monkeypatch):
    def offline():
        raise PSXConnectionError("PSX unreachable")
    monkeypatch.setattr(market, "fetch_market_listing", offline)

    data = agent.collect("OGDC")

    assert data.peers.tickers == []
    assert len(data.prices) == 2
    assert any("market_listing unavailable" in w for w in data.warnings)


def test_collect_many(calls, agent):
    results = agent.collect_many(["OGDC", "mebl"])
    assert list(results) == ["OGDC", "MEBL"]


def test_unsupported_ticker_is_rejected_before_any_fetch(calls, agent):
    with pytest.raises(UnsupportedTickerError):
        agent.collect("AAPL")
    assert all(count == 0 for count in calls.values())


@pytest.mark.parametrize(
    "raw, expected",
    [("ogdc", "OGDC"), (" MEBL ", "MEBL"), ("HUBCXD", "HUBC"), ("FFCXB", "FFC")],
)
def test_resolve_ticker(raw, expected):
    assert resolve_ticker(raw) == expected


def test_default_universe_is_the_supported_tickers(agent):
    assert agent.universe == config.SUPPORTED_TICKERS


def test_universe_from_the_selection_stage_is_accepted(calls, tmp_path):
    agent = DataCollectionAgent(cache=ResponseCache(tmp_path),
                                universe=["OGDC", "LUCK"])

    assert agent.collect("luck").ticker == "LUCK"
    assert list(agent.collect_many()) == ["OGDC", "LUCK"]
    with pytest.raises(UnsupportedTickerError):
        agent.collect("MEBL")  # supported by default, but not in this universe


# ---------------------------------------------------------------------------
# Permanent history and market-aware refreshing
# ---------------------------------------------------------------------------

from datetime import datetime

from stockmind.data.history_store import HistoryStore
from stockmind.data.market_clock import PKT, MarketClock, MarketState


def _set_prices(monkeypatch, frame):
    def fetch(ticker):
        return {"prices": frame, "price_issues": frame.iloc[0:0]}
    monkeypatch.setitem(data_collection.SOURCES, "prices", (fetch, None))


def test_prices_that_leave_the_source_window_are_kept(calls, agent, monkeypatch):
    agent.collect("OGDC")  # stores 2026-10-29 and 2026-10-30
    monkeypatch.setitem(config.CACHE_MAX_AGE, "prices", timedelta(0))
    later = PRICES.assign(date=pd.to_datetime(["2026-10-30", "2026-11-02"]))
    _set_prices(monkeypatch, later)  # the source no longer shows 10-29

    data = agent.collect("OGDC")

    assert [f"{d:%m-%d}" for d in data.prices["date"]] == ["10-29", "10-30", "11-02"]
    assert list(data.prices.columns) == list(PRICES.columns) + [
        c for c in data.prices.columns if c not in PRICES.columns]


def test_history_store_is_used_when_source_and_cache_are_empty(calls, tmp_path, monkeypatch):
    DataCollectionAgent(cache=ResponseCache(tmp_path / "c1")).collect("OGDC")
    _break_source(monkeypatch, "prices")

    data = DataCollectionAgent(cache=ResponseCache(tmp_path / "c2")).collect("OGDC")

    assert len(data.prices) == 2
    assert any("permanent history store" in w for w in data.warnings)


def test_new_psx_quarter_refreshes_the_statements_at_once(calls, agent, monkeypatch):
    def page(periods):
        financials = pd.DataFrame({"period_type": "quarterly", "period": periods,
                                   "metric": "eps", "value": 1.0})
        return {"profile": {"name": "Test Co", "equity": {"face_value": 10.0}},
                "financials": financials, "ratios": pd.DataFrame()}

    def serve(periods):
        monkeypatch.setitem(data_collection.SOURCES, "company_page",
                            (lambda ticker: page(periods),
                             data_collection.SOURCES["company_page"][1]))

    serve(["Q4 2026"])
    agent.collect("OGDC")
    agent.collect("OGDC")
    assert calls["income_statement"] == 1  # nothing new, weekly cache used

    monkeypatch.setitem(config.CACHE_MAX_AGE, "company_page", timedelta(0))
    serve(["Q4 2026", "Q1 2027"])
    agent.collect("OGDC")

    assert calls["income_statement"] == 2 and calls["balance_sheet"] == 2


MONDAY_11 = datetime(2026, 11, 23, 11, 0, tzinfo=PKT)


def test_an_unfinished_session_is_flagged_and_never_stored(calls, tmp_path, monkeypatch):
    # During a session PSX's daily history already includes today's
    # unfinished row (seen in the session check on 2026-11-23).
    today = pd.DataFrame({"date": [pd.Timestamp("2026-11-23")], "open": [11.6],
                          "high": [12.4], "low": [11.4], "close": [12.0],
                          "volume": [5000]})
    _set_prices(monkeypatch, pd.concat([PRICES, today], ignore_index=True))
    state = MarketState("Open", MONDAY_11, 5_000.0, 10.0, MONDAY_11)
    clock = MarketClock(fetch_state=lambda: state, now=lambda: MONDAY_11)

    data = DataCollectionAgent(cache=ResponseCache(tmp_path), clock=clock).collect("OGDC")

    assert data.prices["date"].max() == pd.Timestamp("2026-11-23")
    assert any("session still in progress" in w for w in data.warnings)
    stored, _ = HistoryStore(config.HISTORY_DIR).load("OGDC", "prices")
    assert stored["date"].max() == pd.Timestamp("2026-10-30")


# ---------------------------------------------------------------------------
# News for the Sentiment Agent
# ---------------------------------------------------------------------------

def test_news_combines_announcements_and_matching_headlines(calls, agent):
    data = agent.collect("OGDC")

    assert data.news["article_id"].tolist() == [
        "rss-2", "rss-1", "rss-4", "psx-2", "archive-2", "psx-1"]
    tagged = data.news.set_index("article_id")["relevance"]
    assert tagged["rss-1"] == "company"   # names the company
    assert tagged["rss-2"] == "market"    # KSE-100 report
    assert "rss-3" not in tagged          # unrelated headline dropped
    assert list(data.news.columns) == news.NEWS_COLUMNS


def test_news_feeds_are_downloaded_once_for_all_companies(calls, agent):
    agent.collect("OGDC")
    agent.collect("MEBL")

    assert calls["news_feeds"] == 1
    assert calls["announcements"] == 2          # one per company
    assert calls["announcement_history"] == 2


def test_headlines_are_kept_after_they_leave_the_feed(calls, agent, monkeypatch):
    agent.collect("OGDC")
    monkeypatch.setitem(config.CACHE_MAX_AGE, "news_feeds", timedelta(0))
    monkeypatch.setattr(news, "fetch_feeds",
                        lambda: {"items": FEED_ITEMS.iloc[[1]], "failed": []})

    data = agent.collect("OGDC")

    assert {"rss-1", "rss-2"} <= set(data.news["article_id"])


def test_news_outage_does_not_stop_collection(calls, agent, monkeypatch):
    def offline(*args):
        raise PSXConnectionError("PSX unreachable")
    for function, _ in NEWS_FAKES.values():
        monkeypatch.setattr(news, function, offline)

    data = agent.collect("OGDC")

    assert data.news.empty
    assert len(data.prices) == 2
    assert any("OGDC:announcements unavailable" in w for w in data.warnings)


def test_failed_announcement_history_is_retried(calls, agent, monkeypatch):
    def empty_answer(*args):
        raise ValueError("PSX returned no announcements for OGDC")
    monkeypatch.setattr(news, "fetch_announcement_history", empty_answer)
    first = agent.collect("OGDC")
    assert any("announcement_history unavailable" in w for w in first.warnings)

    monkeypatch.setattr(news, "fetch_announcement_history",
                        lambda *args: ANNOUNCEMENT_HISTORY)
    second = agent.collect("OGDC")

    assert "psx-1" in set(second.news["article_id"])


def test_partly_failed_feeds_are_reported(calls, agent, monkeypatch):
    monkeypatch.setattr(news, "fetch_feeds",
                        lambda: {"items": FEED_ITEMS, "failed": ["dawn-business"]})

    data = agent.collect("OGDC")

    assert any("dawn-business" in w for w in data.warnings)


def test_press_archive_adds_older_headlines(calls, agent):
    data = agent.collect("OGDC")
    ids = set(data.news["article_id"])

    assert "archive-2" in ids          # "Ogdc plans ...": ticker in any case
    assert "archive-3" not in ids      # not about OGDC
    # The same story in the feed and the archive is kept once, from the feed.
    assert "rss-4" in ids and "archive-1" not in ids
    assert calls["press_archive"] == 1 and calls["press_latest"] == 1


def test_press_archive_is_shared_by_every_company(calls, agent):
    agent.collect("OGDC")
    agent.collect("MEBL")

    assert calls["press_archive"] == 1
    assert calls["press_latest"] == 1


def test_stored_headlines_follow_todays_matching_rules(calls, agent, monkeypatch):
    agent.collect("OGDC")  # stores rss-2, a KSE-100 market report
    monkeypatch.setattr(config, "NEWS_MARKET_KEYWORDS", ("bourse",))

    data = agent.collect("OGDC")

    assert "rss-2" not in set(data.news["article_id"])
    assert "rss-1" in set(data.news["article_id"])


# ---------------------------------------------------------------------------
# Market index for the Risk Agent
# ---------------------------------------------------------------------------

def test_market_index_is_shared_by_every_company(calls, agent):
    agent.collect("OGDC")
    agent.collect("MEBL")
    assert calls["market_index"] == 1


def test_market_index_outage_does_not_stop_collection(calls, agent, monkeypatch):
    def offline(symbol):
        raise PSXConnectionError("PSX unreachable")
    monkeypatch.setattr(data_collection, "_fetch_market_index", offline)

    data = agent.collect("OGDC")

    assert data.market_index.empty
    assert len(data.prices) == 2
    assert any("KSE100:market_index unavailable" in w for w in data.warnings)


def test_market_index_falls_back_to_the_history_store(calls, agent, monkeypatch, tmp_path):
    agent.collect("OGDC")      # stores the index history

    def offline(symbol):
        raise PSXConnectionError("PSX unreachable")
    monkeypatch.setattr(data_collection, "_fetch_market_index", offline)
    emptied = DataCollectionAgent(cache=ResponseCache(tmp_path / "new-cache"))
    data = emptied.collect("OGDC")

    assert data.market_index["close"].tolist() == [101.0, 102.0]
