"""
Yahoo Finance (yfinance) data backend - free alternative to Financial Datasets API.
Use by setting USE_YFINANCE=true in .env (no API key required).
"""
from __future__ import annotations

import datetime
from datetime import timezone
from typing import Any

import pandas as pd
import yfinance as yf

from src.data.cache import get_cache
from src.data.models import (
    CompanyNews,
    FinancialMetrics,
    LineItem,
    Price,
    InsiderTrade,
)

_cache = get_cache()

# Map our line item names to yfinance row names (income_stmt, balance_sheet, cashflow)
LINE_ITEM_TO_YFINANCE: dict[str, tuple[str, str]] = {
    "capital_expenditure": ("cashflow", "Capital Expenditure"),
    "depreciation_and_amortization": ("income_stmt", "Depreciation And Amortization"),
    "net_income": ("income_stmt", "Net Income"),
    "outstanding_shares": ("balance_sheet", "Share Issued"),  # or from info
    "total_assets": ("balance_sheet", "Total Assets"),
    "total_liabilities": ("balance_sheet", "Total Liabilities Net Minority Interest"),
    "shareholders_equity": ("balance_sheet", "Stockholders Equity"),
    "dividends_and_other_cash_distributions": ("cashflow", "Dividends Paid"),
    "issuance_or_purchase_of_equity_shares": ("cashflow", "Common Stock Issuance"),
    "gross_profit": ("income_stmt", "Gross Profit"),
    "revenue": ("income_stmt", "Total Revenue"),
    "free_cash_flow": ("cashflow", "Free Cash Flow"),
    "operating_cash_flow": ("cashflow", "Operating Cash Flow"),
    "total_revenue": ("income_stmt", "Total Revenue"),
    "ebitda": ("income_stmt", "EBITDA"),
    "current_assets": ("balance_sheet", "Current Assets"),
    "current_liabilities": ("balance_sheet", "Current Liabilities"),
}


def _normalize_key(name: str) -> str:
    """Convert 'Total Revenue' -> 'total_revenue'."""
    return name.lower().replace(" ", "_").replace("-", "_") if name else ""


def get_prices(ticker: str, start_date: str, end_date: str, api_key: str = None) -> list[Price]:
    """Fetch price data using yfinance (cache-aware)."""
    cache_key = f"{ticker}_{start_date}_{end_date}"
    if cached_data := _cache.get_prices(cache_key):
        return [Price(**p) for p in cached_data]

    try:
        obj = yf.Ticker(ticker)
        # end_date is exclusive in yfinance; add a day so the end date is included
        end_d = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()
        end_plus = (end_d + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        hist = obj.history(start=start_date, end=end_plus, auto_adjust=False)
        if hist is None or hist.empty:
            return []
        hist = hist.rename(columns={
            "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume",
        })
        hist["time"] = hist.index.strftime("%Y-%m-%d")
        if "volume" not in hist.columns:
            hist["volume"] = 0
        hist["volume"] = hist["volume"].fillna(0).astype(int)
        prices = [
            Price(
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=int(row["volume"]),
                time=row["time"],
            )
            for _, row in hist.iterrows()
        ]
        _cache.set_prices(cache_key, [p.model_dump() for p in prices])
        return prices
    except Exception:
        return []


def _info_to_metrics(ticker: str, info: dict[str, Any], report_period: str, period: str, currency: str) -> FinancialMetrics:
    """Build one FinancialMetrics from yfinance info dict."""
    def get(key: str, default=None):
        v = info.get(key)
        if v is None or (isinstance(v, float) and (v != v or abs(v) == float("inf"))):
            return default
        return v

    return FinancialMetrics(
        ticker=ticker,
        report_period=report_period,
        period=period,
        currency=currency or "USD",
        market_cap=get("marketCap"),
        enterprise_value=get("enterpriseValue"),
        price_to_earnings_ratio=get("trailingPE"),
        price_to_book_ratio=get("priceToBook"),
        price_to_sales_ratio=get("priceToSalesTrailing12Months"),
        enterprise_value_to_ebitda_ratio=get("enterpriseToEbitda"),
        enterprise_value_to_revenue_ratio=get("enterpriseToRevenue"),
        free_cash_flow_yield=get("freeCashflowYield"),
        peg_ratio=get("pegRatio"),
        gross_margin=get("grossMargins"),
        operating_margin=get("operatingMargins"),
        net_margin=get("profitMargins"),
        return_on_equity=get("returnOnEquity"),
        return_on_assets=get("returnOnAssets"),
        return_on_invested_capital=get("returnOnCapital"),
        asset_turnover=None,
        inventory_turnover=None,
        receivables_turnover=None,
        days_sales_outstanding=None,
        operating_cycle=None,
        working_capital_turnover=None,
        current_ratio=get("currentRatio"),
        quick_ratio=get("quickRatio"),
        cash_ratio=None,
        operating_cash_flow_ratio=None,
        debt_to_equity=get("debtToEquity"),
        debt_to_assets=None,
        interest_coverage=None,
        revenue_growth=get("revenueGrowth"),
        earnings_growth=get("earningsGrowth"),
        book_value_growth=None,
        earnings_per_share_growth=None,
        free_cash_flow_growth=None,
        operating_income_growth=None,
        ebitda_growth=None,
        payout_ratio=get("payoutRatio"),
        earnings_per_share=get("trailingEps"),
        book_value_per_share=get("bookValue"),
        free_cash_flow_per_share=None,
    )


def get_financial_metrics(
    ticker: str,
    end_date: str,
    period: str = "ttm",
    limit: int = 10,
    api_key: str = None,
) -> list[FinancialMetrics]:
    """Fetch financial metrics using yfinance (cache-aware)."""
    cache_key = f"{ticker}_{period}_{end_date}_{limit}"
    if cached_data := _cache.get_financial_metrics(cache_key):
        return [FinancialMetrics(**m) for m in cached_data]

    try:
        obj = yf.Ticker(ticker)
        info = obj.info
        if not info or "symbol" not in info:
            return []
        currency = info.get("currency", "USD") or "USD"
        # Build one primary row from info (TTM/latest)
        metrics_list = [
            _info_to_metrics(ticker, info, end_date, period, currency),
        ]
        # Optionally add a few historical from quarterly_financials if we had parsed them
        _cache.set_financial_metrics(cache_key, [m.model_dump() for m in metrics_list])
        return metrics_list
    except Exception:
        return []


def _get_df(obj: yf.Ticker, kind: str) -> pd.DataFrame | None:
    if kind == "income_stmt":
        return obj.income_stmt
    if kind == "balance_sheet":
        return obj.balance_sheet
    if kind == "cashflow":
        return obj.cashflow
    return None


def search_line_items(
    ticker: str,
    line_items: list[str],
    end_date: str,
    period: str = "ttm",
    limit: int = 10,
    api_key: str = None,
) -> list[LineItem]:
    """Fetch line items from yfinance financials/balance_sheet/cashflow. One LineItem per report period."""
    try:
        obj = yf.Ticker(ticker)
        info = obj.info or {}
        currency = info.get("currency") or "USD"
        if not isinstance(currency, str):
            currency = "USD"

        income = obj.income_stmt
        balance = obj.balance_sheet
        cashflow = obj.cashflow
        if period in ("quarterly", "quarter"):
            income = getattr(obj, "quarterly_income_stmt", None) or income
            balance = getattr(obj, "quarterly_balance_sheet", None) or balance
            cashflow = getattr(obj, "quarterly_cashflow", None) or cashflow
        if income is None:
            income = pd.DataFrame()
        if balance is None:
            balance = pd.DataFrame()
        if cashflow is None:
            cashflow = pd.DataFrame()

        # Collect all report periods (dates) from the three dataframes
        all_dates: list[Any] = []
        for df in (income, balance, cashflow):
            if df is not None and not df.empty:
                for c in df.columns:
                    if c not in all_dates:
                        all_dates.append(c)
        if not all_dates:
            return []

        def date_str(col: Any) -> str:
            try:
                return col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)[:10]
            except Exception:
                return str(col)[:10]

        # Build one LineItem per report period (most recent first), with all line item values
        result: list[LineItem] = []
        for col in all_dates:
            report_period = date_str(col)
            base: dict[str, Any] = {
                "ticker": ticker,
                "report_period": report_period,
                "period": period,
                "currency": currency,
            }
            for our_name in line_items:
                spec = LINE_ITEM_TO_YFINANCE.get(our_name)
                if not spec:
                    continue
                sheet_kind, row_name = spec
                df = _get_df(obj, sheet_kind)
                if df is None or df.empty or row_name not in df.index:
                    continue
                try:
                    val = df.loc[row_name, col]
                except Exception:
                    continue
                if pd.isna(val):
                    continue
                try:
                    base[our_name] = float(val)
                except (TypeError, ValueError):
                    continue
            if len(base) > 4:  # at least one line item value
                result.append(LineItem(**base))

        # Sort by report_period descending (most recent first), then take limit
        result.sort(key=lambda x: x.report_period, reverse=True)
        return result[:limit]
    except Exception:
        return []


def get_insider_trades(
    ticker: str,
    end_date: str,
    start_date: str | None = None,
    limit: int = 1000,
    api_key: str = None,
) -> list[InsiderTrade]:
    """yfinance does not provide insider trades; return empty list."""
    return []


def get_company_news(
    ticker: str,
    end_date: str,
    start_date: str | None = None,
    limit: int = 1000,
    api_key: str = None,
) -> list[CompanyNews]:
    """Fetch company news from yfinance (cache-aware)."""
    cache_key = f"{ticker}_{start_date or 'none'}_{end_date}_{limit}"
    if cached_data := _cache.get_company_news(cache_key):
        return [CompanyNews(**n) for n in cached_data]

    try:
        obj = yf.Ticker(ticker)
        raw = getattr(obj, "news", None) or []
        if callable(raw):
            raw = raw() if callable(getattr(raw, "__call__", None)) else []
        news_list: list[CompanyNews] = []
        for i, item in enumerate(raw[:limit]):
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or (item.get("link") or "")[:80] or "No title").strip()
            url = item.get("link") or item.get("url") or ""
            publisher = item.get("publisher") or item.get("source") or "Yahoo Finance"
            pub_ts = item.get("providerPublishTime") or item.get("published")
            if isinstance(pub_ts, (int, float)):
                date = datetime.datetime.utcfromtimestamp(pub_ts).strftime("%Y-%m-%dT%H:%M:%SZ")
            elif isinstance(pub_ts, str):
                date = pub_ts[:19] + "Z" if len(pub_ts) >= 19 else pub_ts
            else:
                date = datetime.datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            news_list.append(
                CompanyNews(
                    ticker=ticker,
                    title=title,
                    author=publisher,
                    source=publisher,
                    date=date,
                    url=url,
                    sentiment=None,
                )
            )
        if news_list:
            _cache.set_company_news(cache_key, [n.model_dump() for n in news_list])
        return news_list
    except Exception:
        return []


def get_market_cap(ticker: str, end_date: str, api_key: str = None) -> float | None:
    """Fetch market cap from yfinance (from .info)."""
    try:
        obj = yf.Ticker(ticker)
        info = obj.info or {}
        cap = info.get("marketCap")
        if cap is not None and not (isinstance(cap, float) and (cap != cap or cap == float("inf"))):
            return float(cap)
        return None
    except Exception:
        return None


def prices_to_df(prices: list[Price]) -> pd.DataFrame:
    """Convert list of Price to DataFrame (same as api.prices_to_df)."""
    df = pd.DataFrame([p.model_dump() for p in prices])
    df["Date"] = pd.to_datetime(df["time"])
    df.set_index("Date", inplace=True)
    for col in ["open", "close", "high", "low", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.sort_index(inplace=True)
    return df


def get_price_data(ticker: str, start_date: str, end_date: str, api_key: str = None) -> pd.DataFrame:
    """Return price data as DataFrame."""
    prices = get_prices(ticker, start_date, end_date, api_key=api_key)
    return prices_to_df(prices)
