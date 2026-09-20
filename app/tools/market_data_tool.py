"""
market_data_tool.py
────────────────────
LangChain-compatible tools for fetching live and historical market data.

How LangChain tools work:
  - @tool decorator converts a Python function into a LangChain BaseTool
  - The docstring becomes the tool's description — the LLM reads this to
    decide WHEN to call the tool and WHAT arguments to pass
  - Type hints on arguments become the tool's input schema (Pydantic)
  - The return value is passed back to the agent as an observation

Agent usage flow:
  LangGraph node → agent decides to call tool → tool executes →
  result returned as string observation → agent uses it in next step

All tools are ASYNC because market_service uses run_in_executor internally.
Tools must return strings (or JSON strings) — not dicts — so the LLM
can read the result as plain text in its context window.
"""

import json
import logging
import asyncio
from langchain_core.tools import tool
from app.services.market_service import (
    get_current_price,
    get_current_prices,
    get_historical_prices,
    get_daily_returns,
    get_ticker_info,
)

logger = logging.getLogger(__name__)


@tool
async def fetch_stock_price(ticker: str) -> str:
    """
    Fetch the latest market price for a single stock ticker.

    Use this tool when the user asks:
    - 'What is the current price of AAPL?'
    - 'How much is Tesla trading at?'
    - 'What's the price of MSFT right now?'

    Args:
        ticker: Stock ticker symbol, e.g. 'AAPL', 'MSFT', 'GOOGL'

    Returns:
        Latest closing price as a formatted string.
    """
    try:
        price = await get_current_price(ticker.upper())
        if price is None:
            return f"Could not fetch price for {ticker}. The ticker may be invalid or delisted."
        return f"The current price of {ticker.upper()} is ${price:,.2f}."
    except Exception as e:
        logger.error(f"fetch_stock_price error for {ticker}: {e}")
        return f"Error fetching price for {ticker}: {str(e)}"


@tool
async def fetch_multiple_prices(tickers_csv: str) -> str:
    """
    Fetch the latest prices for multiple stock tickers in a single API call.

    Use this tool when the user asks about prices for several stocks at once:
    - 'What are the prices of AAPL, MSFT, and GOOGL?'
    - 'Show me current prices for my watchlist: TSLA, NVDA, AMZN'

    Args:
        tickers_csv: Comma-separated ticker symbols, e.g. 'AAPL,MSFT,GOOGL'

    Returns:
        JSON string mapping each ticker to its latest price.
    """
    try:
        tickers = [t.strip().upper() for t in tickers_csv.split(",") if t.strip()]
        if not tickers:
            return "No valid tickers provided."

        prices = await get_current_prices(tickers)
        if not prices:
            return f"Could not fetch prices for: {', '.join(tickers)}"

        # Format as readable price table
        lines = [f"  {ticker}: ${price:,.2f}" for ticker, price in sorted(prices.items())]
        return "Current prices:\n" + "\n".join(lines)
    except Exception as e:
        logger.error(f"fetch_multiple_prices error: {e}")
        return f"Error fetching prices: {str(e)}"


@tool
async def fetch_stock_info(ticker: str) -> str:
    """
    Fetch fundamental information about a stock: sector, market cap, PE ratio,
    52-week high/low, dividend yield, and beta.

    Use this tool when the user asks:
    - 'Tell me about Apple stock'
    - 'What sector is NVDA in?'
    - 'What is the PE ratio of MSFT?'
    - 'What's the market cap of Tesla?'

    Args:
        ticker: Stock ticker symbol, e.g. 'AAPL'

    Returns:
        JSON string with fundamental data for the ticker.
    """
    try:
        info = await get_ticker_info(ticker.upper())
        if "error" in info:
            return f"Could not fetch info for {ticker}: {info['error']}"

        # Format as human-readable summary
        result = {
            "ticker": info["ticker"],
            "name": info.get("name", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": f"${info['market_cap']:,.0f}" if info.get("market_cap") else "N/A",
            "pe_ratio": round(info["pe_ratio"], 2) if info.get("pe_ratio") else "N/A",
            "52_week_high": f"${info['52w_high']:,.2f}" if info.get("52w_high") else "N/A",
            "52_week_low": f"${info['52w_low']:,.2f}" if info.get("52w_low") else "N/A",
            "dividend_yield": f"{info['dividend_yield']*100:.2f}%" if info.get("dividend_yield") else "N/A",
            "beta": round(info["beta"], 3) if info.get("beta") else "N/A",
            "currency": info.get("currency", "USD"),
        }
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"fetch_stock_info error for {ticker}: {e}")
        return f"Error fetching info for {ticker}: {str(e)}"


@tool
async def fetch_price_history(ticker: str, lookback_days: int = 252) -> str:
    """
    Fetch historical OHLCV (Open, High, Low, Close, Volume) price data
    for a stock over a specified number of trading days.

    Use this tool when the user asks:
    - 'Show me AAPL price history for the last year'
    - 'What has TSLA done over the past 6 months?'
    - 'Get historical data for MSFT'

    Args:
        ticker:        Stock ticker symbol, e.g. 'AAPL'
        lookback_days: Number of trading days of history (default: 252 = 1 year)
                       Use 63 for 3 months, 126 for 6 months, 504 for 2 years.

    Returns:
        Summary statistics of the price history (not raw data — too large for LLM context).
    """
    try:
        df = await get_historical_prices(ticker.upper(), lookback_days)
        if df.empty:
            return f"No historical data found for {ticker}."

        start_price = float(df["Close"].iloc[0])
        end_price = float(df["Close"].iloc[-1])
        pct_change = ((end_price - start_price) / start_price) * 100

        summary = {
            "ticker": ticker.upper(),
            "period_days": len(df),
            "start_date": str(df.index[0].date()),
            "end_date": str(df.index[-1].date()),
            "start_price": round(start_price, 2),
            "end_price": round(end_price, 2),
            "period_return_pct": round(pct_change, 2),
            "period_high": round(float(df["High"].max()), 2),
            "period_low": round(float(df["Low"].min()), 2),
            "avg_daily_volume": round(float(df["Volume"].mean()), 0),
        }
        return json.dumps(summary, indent=2)
    except Exception as e:
        logger.error(f"fetch_price_history error for {ticker}: {e}")
        return f"Error fetching history for {ticker}: {str(e)}"


@tool
async def fetch_daily_returns(ticker: str, lookback_days: int = 252) -> str:
    """
    Fetch daily percentage returns for a stock. Used internally by risk tools.
    Only call this directly if you need raw return data for custom calculations.

    Args:
        ticker:        Stock ticker symbol
        lookback_days: Number of trading days

    Returns:
        Summary statistics of daily returns (mean, std, min, max).
    """
    try:
        returns = await get_daily_returns(ticker.upper(), lookback_days)
        if not returns:
            return f"No return data available for {ticker}."

        import numpy as np
        arr = [r for r in returns]
        summary = {
            "ticker": ticker.upper(),
            "n_days": len(arr),
            "mean_daily_return_pct": round(float(sum(arr) / len(arr)) * 100, 4),
            "std_daily_return_pct": round(float(np.std(arr)) * 100, 4),
            "min_daily_return_pct": round(min(arr) * 100, 4),
            "max_daily_return_pct": round(max(arr) * 100, 4),
            "positive_days": sum(1 for r in arr if r > 0),
            "negative_days": sum(1 for r in arr if r < 0),
        }
        return json.dumps(summary, indent=2)
    except Exception as e:
        logger.error(f"fetch_daily_returns error for {ticker}: {e}")
        return f"Error fetching returns for {ticker}: {str(e)}"