"""
market_service.py
─────────────────
Fetches live and historical market data via yfinance.

Provides:
  - get_current_prices(tickers)   → {ticker: price}
  - get_daily_returns(ticker, days) → [float, ...]
  - refresh_portfolio_prices(portfolio) → updated holdings dict

Flow:
  portfolio_routes → market_service → yfinance (Yahoo Finance API)
  portfolio_service / risk_service → market_service
"""

import logging
import asyncio
from typing import Optional
import yfinance as yf

from app.config.constants import DEFAULT_LOOKBACK_DAYS

logger = logging.getLogger(__name__)

# Well-known Indian tickers that need .NS suffix on Yahoo Finance
# This is used as a fast-path before attempting network fallback
_INDIAN_TICKER_HINTS = {
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
    "INFY", "LT", "BAJFINANCE", "MARUTI", "HCLTECH", "WIPRO", "TITAN",
    "SUNPHARMA", "ULTRACEMCO", "NESTLEIND", "POWERGRID", "NTPC",
    "TATAMOTORS", "TATASTEEL", "ONGC", "ADANIENT", "ADANIPORTS",
    "TECHM", "HINDUNILVR", "ITC", "KOTAKBANK", "AXISBANK", "INDUSINDBK",
    "ASIANPAINT", "DRREDDY", "CIPLA", "COALINDIA", "HEROMOTOCO",
    "EICHERMOT", "DIVISLAB", "BAJAJFINSV", "GRASIM", "BPCL", "JSWSTEEL",
    "HINDALCO", "APOLLOHOSP", "TATACONSUM", "LTIM", "BRITANNIA",
    "SBILIFE", "HDFCLIFE",
}


def _resolve_ticker(ticker: str) -> str:
    """
    Resolve a ticker to its Yahoo Finance symbol.
    If the ticker has no exchange suffix and matches a known Indian stock,
    append '.NS' (NSE).  For unknown tickers, try as-is first, then
    fall back to .NS and .BO.
    """
    # Already has an exchange suffix — use as-is
    if "." in ticker:
        return ticker

    # Fast-path: known Indian ticker
    upper = ticker.upper()
    if upper in _INDIAN_TICKER_HINTS:
        return f"{upper}.NS"

    # Try the ticker as-is with a quick check
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period="5d")
        if not hist.empty:
            return ticker
    except Exception:
        pass

    # Fallback: try .NS (NSE India)
    try:
        tk = yf.Ticker(f"{ticker}.NS")
        hist = tk.history(period="5d")
        if not hist.empty:
            logger.info(f"Resolved {ticker} → {ticker}.NS")
            return f"{ticker}.NS"
    except Exception:
        pass

    # Final fallback: return as-is (will fail gracefully downstream)
    return ticker


# ─── Price fetching ───────────────────────────────────────────────────────────

def _fetch_current_price(ticker: str) -> Optional[float]:
    """
    Synchronous helper — fetch the latest closing price for a single ticker.

    Uses yfinance's fast_info.last_price when available, falling back to
    the last row of 5-day history.
    """
    try:
        ticker = _resolve_ticker(ticker)
        tk = yf.Ticker(ticker)

        # fast_info is the quickest path
        price = getattr(tk.fast_info, "last_price", None)
        if price and price > 0:
            return float(price)

        # Fallback: last close from recent history
        hist = tk.history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])

        logger.warning(f"No price data for {ticker}")
        return None
    except Exception as e:
        logger.error(f"Error fetching price for {ticker}: {e}")
        return None


async def get_current_prices(tickers: list[str]) -> dict[str, Optional[float]]:
    """
    Fetch current market prices for a list of tickers.
    Runs synchronous yfinance calls in a thread pool so the event loop
    is never blocked.

    Returns:
        {ticker: price_or_None}
    """
    loop = asyncio.get_event_loop()

    async def _fetch(ticker: str) -> tuple[str, Optional[float]]:
        price = await loop.run_in_executor(None, _fetch_current_price, ticker)
        return ticker, price

    results = await asyncio.gather(*[_fetch(t) for t in tickers])
    return dict(results)


async def get_current_price(ticker: str) -> Optional[float]:
    """Async alias for a single ticker."""
    prices = await get_current_prices([ticker])
    return prices.get(ticker)


# ─── Historical returns ──────────────────────────────────────────────────────

def _fetch_daily_returns(ticker: str, lookback_days: int) -> list[float]:
    """
    Synchronous helper — compute daily percentage returns from historical
    closing prices.

    Daily return formula: r_t = (P_t / P_{t-1}) − 1
    """
    try:
        ticker = _resolve_ticker(ticker)
        tk = yf.Ticker(ticker)
        # Fetch slightly more than needed to account for weekends / holidays
        hist = tk.history(period=f"{int(lookback_days * 1.5)}d")

        if hist.empty or len(hist) < 2:
            logger.warning(f"Insufficient history for {ticker}")
            return []

        closes = hist["Close"].dropna()
        returns = closes.pct_change().dropna().tolist()

        # Trim to requested length
        if len(returns) > lookback_days:
            returns = returns[-lookback_days:]

        return returns
    except Exception as e:
        logger.error(f"Error fetching returns for {ticker}: {e}")
        return []


async def get_daily_returns(
    ticker: str,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> list[float]:
    """
    Async wrapper around _fetch_daily_returns.

    Args:
        ticker:        Yahoo Finance ticker symbol (e.g. "AAPL", "RELIANCE.NS")
        lookback_days: Number of trading days of returns to return

    Returns:
        List of daily percentage returns (most recent last).
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_daily_returns, ticker, lookback_days)


def _fetch_historical_prices(ticker: str, lookback_days: int):
    """Sync helper for OHLCV data."""
    import pandas as pd
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period=f"{lookback_days}d")
        return hist
    except Exception as e:
        logger.error(f"Error fetching historical prices for {ticker}: {e}")
        return pd.DataFrame()

async def get_historical_prices(ticker: str, lookback_days: int):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_historical_prices, ticker, lookback_days)

def _fetch_ticker_info(ticker: str) -> dict:
    """Sync helper for company fundamentals."""
    try:
        tk = yf.Ticker(ticker)
        info = tk.info
        if not info:
            return {"error": "No data returned."}
        
        return {
            "ticker": ticker,
            "name": info.get("shortName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap"),
            "pe_ratio": info.get("trailingPE") or info.get("forwardPE"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
            "dividend_yield": info.get("dividendYield"),
            "beta": info.get("beta"),
            "currency": info.get("currency", "USD"),
        }
    except Exception as e:
        logger.error(f"Error fetching ticker info for {ticker}: {e}")
        return {"error": str(e)}

async def get_ticker_info(ticker: str) -> dict:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _fetch_ticker_info, ticker)


# ─── Portfolio price refresh ─────────────────────────────────────────────────

async def refresh_portfolio_prices(portfolio: dict) -> dict:
    """
    Refresh current_price, current_value, and weight for every holding
    in a portfolio, then recalculate portfolio-level totals (PnL etc.).

    Steps:
    1. Extract all tickers from holdings
    2. Batch-fetch current prices
    3. Update each holding's current_price, current_value
    4. Compute total_value = Σ(current_value)
    5. Set each holding's weight = current_value / total_value
    6. Compute total_cost, total_pnl, total_pnl_pct

    Args:
        portfolio: dict as read from MongoDB (with "holdings" list)

    Returns:
        dict of updated fields suitable for crud.update_portfolio()
    """
    holdings = portfolio.get("holdings", [])
    if not holdings:
        logger.info("No holdings to refresh.")
        return {}

    tickers = [h["ticker"] for h in holdings]
    prices = await get_current_prices(tickers)

    total_value = 0.0
    total_cost = 0.0
    updated_holdings = []

    for h in holdings:
        ticker = h["ticker"]
        qty = h["quantity"]
        avg_buy = h["avg_buy_price"]

        current_price = prices.get(ticker)
        if current_price is None:
            # Keep the previous price if available, otherwise fallback to avg_buy
            current_price = h.get("current_price") or avg_buy
            logger.warning(f"Using fallback price for {ticker}: {current_price}")

        current_value = qty * current_price
        cost_basis = qty * avg_buy
        total_value += current_value
        total_cost += cost_basis

        updated_holdings.append({
            **h,
            "current_price": round(current_price, 4),
            "current_value": round(current_value, 2),
        })

    # Compute weights (after we know total_value)
    if total_value > 0:
        for h in updated_holdings:
            h["weight"] = round(h["current_value"] / total_value, 6)
    else:
        for h in updated_holdings:
            h["weight"] = 0.0

    total_pnl = total_value - total_cost
    total_pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0.0

    logger.info(
        f"Refreshed {len(updated_holdings)} holdings. "
        f"Total value: {total_value:.2f}, PnL: {total_pnl:.2f} ({total_pnl_pct:.2f}%)"
    )

    return {
        "holdings": updated_holdings,
        "total_value": round(total_value, 2),
        "total_cost": round(total_cost, 2),
        "total_pnl": round(total_pnl, 2),
        "total_pnl_pct": round(total_pnl_pct, 4),
    }
