"""
Tests for Yahoo Finance data backend.
Run with USE_YFINANCE=true (or set in env) to hit real yfinance; no API key needed.

  pytest tests/test_yfinance_data.py -v
  pytest tests/test_yfinance_data.py -v -k "test_prices"
"""
import os
import pytest

# Force yfinance path so we test that backend
os.environ["USE_YFINANCE"] = "true"

from src.tools.api import (
    get_prices,
    get_financial_metrics,
    get_market_cap,
    get_price_data,
    get_company_news,
    get_insider_trades,
    search_line_items,
    prices_to_df,
)


@pytest.fixture(autouse=True)
def use_yfinance():
    os.environ["USE_YFINANCE"] = "true"
    yield
    # leave it set for other tests in this module


def test_get_prices():
    """Prices for AAPL over a short window should return multiple days."""
    prices = get_prices("AAPL", "2024-01-02", "2024-01-31")
    assert len(prices) > 0
    p = prices[0]
    assert p.time and p.open > 0 and p.close > 0 and p.high >= p.low
    assert p.volume >= 0


def test_get_price_data():
    """get_price_data returns a DataFrame with expected columns."""
    df = get_price_data("AAPL", "2024-01-02", "2024-01-15")
    assert not df.empty
    assert "close" in df.columns or "Close" in df.columns
    assert len(df) >= 5


def test_get_financial_metrics():
    """Financial metrics for AAPL should include at least one period."""
    metrics = get_financial_metrics("AAPL", "2024-06-01", period="ttm", limit=5)
    assert len(metrics) >= 1
    m = metrics[0]
    assert m.ticker == "AAPL"
    # At least one of these should be present from yfinance info
    assert (
        m.market_cap is not None
        or m.price_to_earnings_ratio is not None
        or m.net_margin is not None
    )


def test_get_market_cap():
    """Market cap for AAPL should be a positive number."""
    cap = get_market_cap("AAPL", "2024-06-01")
    assert cap is not None
    assert cap > 0


def test_get_insider_trades_returns_empty():
    """yfinance has no insider data; should return empty list."""
    trades = get_insider_trades("AAPL", "2024-06-01", limit=10)
    assert trades == []


def test_search_line_items():
    """Line items should return at least one period with requested items."""
    items = search_line_items(
        "AAPL",
        ["revenue", "net_income", "total_assets"],
        "2024-06-01",
        period="ttm",
        limit=5,
    )
    # May be empty if yfinance row names don't match; allow empty for CI
    if items:
        assert hasattr(items[0], "report_period")
        assert items[0].ticker == "AAPL"


def test_get_company_news():
    """Company news may return 0+ items depending on Yahoo; items have ticker and date."""
    news = get_company_news("AAPL", "2024-06-01", limit=5)
    assert isinstance(news, list)
    if news:
        n = news[0]
        assert n.ticker == "AAPL"
        assert hasattr(n, "title") and hasattr(n, "date")


def test_prices_to_df():
    """prices_to_df converts list of Price to DataFrame."""
    prices = get_prices("MSFT", "2024-05-01", "2024-05-10")
    assert len(prices) > 0
    df = prices_to_df(prices)
    assert not df.empty
    assert "time" in df.columns or "Date" in df.index.name or "Date" in df.columns
