"""
news_tool.py
─────────────
LangChain-compatible tools for fetching financial news and market sentiment.

News sources used:
  1. yfinance news feed  → free, per-ticker news (primary)
  2. NewsAPI             → broader market news (optional, requires API key)

These tools are used by the Financial Agent to provide context about
why a stock is moving or what events might affect a portfolio.

Tools in this file:
  fetch_ticker_news     → recent news articles for a specific stock
  fetch_market_news     → broad market / macro news headlines
  analyse_news_sentiment → simple rule-based sentiment scoring
"""

import json
import logging
from datetime import datetime, timezone
from langchain_core.tools import tool
from app.config.settings import settings

logger = logging.getLogger(__name__)


# ─── yfinance news fetcher (sync, wrapped) ────────────────────────────────────

def _fetch_yf_news(ticker: str, max_articles: int = 5) -> list[dict]:
    """
    Synchronous yfinance news fetch for a ticker.
    yfinance returns raw news dicts with keys:
      title, publisher, link, providerPublishTime, type, uuid

    providerPublishTime is a Unix timestamp (int) → converted to ISO string.
    """
    import yfinance as yf
    t = yf.Ticker(ticker)
    raw_news = t.news or []

    articles = []
    for item in raw_news[:max_articles]:
        pub_time = item.get("providerPublishTime", 0)
        # Convert Unix timestamp to readable datetime string
        published = datetime.fromtimestamp(pub_time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        articles.append({
            "title": item.get("title", "No title"),
            "publisher": item.get("publisher", "Unknown"),
            "published_at": published,
            "url": item.get("link", ""),
            "type": item.get("type", "STORY"),
        })
    return articles


def _fetch_newsapi(query: str, max_articles: int = 5) -> list[dict]:
    """
    Fetch news from NewsAPI.org if NEWS_API_KEY is configured.
    Falls back gracefully if the key is missing.

    NewsAPI endpoint: GET /v2/everything
    Params:
      q        → search query
      sortBy   → 'publishedAt' for most recent first
      pageSize → max articles to return
      language → 'en' for English only
    """
    if not settings.NEWS_API_KEY:
        return []

    import httpx

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "sortBy": "publishedAt",
        "pageSize": max_articles,
        "language": "en",
        "apiKey": settings.NEWS_API_KEY,
    }

    try:
        # httpx is a synchronous HTTP client here (called inside run_in_executor)
        response = httpx.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        articles = []
        for a in data.get("articles", []):
            articles.append({
                "title": a.get("title", ""),
                "publisher": a.get("source", {}).get("name", "Unknown"),
                "published_at": a.get("publishedAt", ""),
                "url": a.get("url", ""),
                "description": a.get("description", ""),
            })
        return articles
    except Exception as e:
        logger.warning(f"NewsAPI fetch failed: {e}")
        return []


# ─── Simple sentiment scorer ──────────────────────────────────────────────────

POSITIVE_WORDS = {
    "surge", "soar", "rally", "gain", "beat", "record", "strong",
    "growth", "profit", "bullish", "upgrade", "outperform", "rise",
    "jump", "exceed", "positive", "boost", "expand", "revenue",
}

NEGATIVE_WORDS = {
    "fall", "drop", "crash", "loss", "miss", "weak", "bearish",
    "downgrade", "underperform", "decline", "cut", "layoff", "risk",
    "concern", "debt", "recession", "sell-off", "plunge", "warning",
}


def _score_sentiment(titles: list[str]) -> dict:
    """
    Rule-based sentiment scoring on news headlines.

    Method:
    - Tokenise each headline into lowercase words
    - Count matches against POSITIVE_WORDS and NEGATIVE_WORDS sets
    - Sentiment score = (positive - negative) / total_signals

    Score range: -1.0 (very bearish) to +1.0 (very bullish)
    This is intentionally simple — the LangGraph financial_agent
    can use an LLM call for deeper semantic sentiment if needed.
    """
    positive_count = 0
    negative_count = 0

    for title in titles:
        words = set(title.lower().split())
        positive_count += len(words & POSITIVE_WORDS)
        negative_count += len(words & NEGATIVE_WORDS)

    total = positive_count + negative_count
    if total == 0:
        score = 0.0
        label = "neutral"
    else:
        score = (positive_count - negative_count) / total
        label = "bullish" if score > 0.2 else "bearish" if score < -0.2 else "neutral"

    return {
        "score": round(score, 3),          # -1.0 to +1.0
        "label": label,
        "positive_signals": positive_count,
        "negative_signals": negative_count,
    }


# ─── LangChain tools ──────────────────────────────────────────────────────────

@tool
async def fetch_ticker_news(ticker: str, max_articles: int = 5) -> str:
    """
    Fetch the latest financial news articles for a specific stock ticker.
    Returns recent headlines, publishers, timestamps, and URLs.

    Use this tool when the user asks:
    - 'What's the latest news on AAPL?'
    - 'Why is Tesla stock moving today?'
    - 'Are there any recent developments for NVDA?'
    - 'What's happening with Microsoft?'

    Args:
        ticker:       Stock ticker symbol, e.g. 'AAPL'
        max_articles: Maximum number of articles to return (default: 5)

    Returns:
        List of recent news articles with titles, publishers, and URLs.
    """
    try:
        import asyncio
        loop = asyncio.get_event_loop()

        # Run sync yfinance call in thread pool (non-blocking)
        articles = await loop.run_in_executor(
            None, lambda: _fetch_yf_news(ticker.upper(), max_articles)
        )

        if not articles:
            return f"No recent news found for {ticker.upper()}."

        # Also get sentiment
        titles = [a["title"] for a in articles]
        sentiment = _score_sentiment(titles)

        output = {
            "ticker": ticker.upper(),
            "article_count": len(articles),
            "sentiment": sentiment,
            "articles": articles,
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"fetch_ticker_news error for {ticker}: {e}")
        return f"Error fetching news for {ticker}: {str(e)}"


@tool
async def fetch_market_news(topic: str = "stock market", max_articles: int = 5) -> str:
    """
    Fetch broad financial market news on a topic using NewsAPI.
    Falls back to a message if NEWS_API_KEY is not configured.

    Use this tool when the user asks:
    - 'What's happening in the stock market today?'
    - 'Give me the latest macro news'
    - 'What are the top financial headlines?'
    - 'Tell me about recent Fed decisions'
    - 'What's the news on inflation?'

    Args:
        topic:        Search query for news, e.g. 'Federal Reserve', 'inflation', 'S&P 500'
        max_articles: Maximum number of articles to return (default: 5)

    Returns:
        List of market news articles with sentiment analysis.
    """
    try:
        import asyncio
        loop = asyncio.get_event_loop()

        articles = await loop.run_in_executor(
            None, lambda: _fetch_newsapi(topic, max_articles)
        )

        if not articles:
            return (
                f"No market news retrieved for '{topic}'. "
                "To enable broad market news, add NEWS_API_KEY to your .env file "
                "(free tier at newsapi.org). Ticker-specific news works without an API key."
            )

        titles = [a["title"] for a in articles]
        sentiment = _score_sentiment(titles)

        output = {
            "topic": topic,
            "article_count": len(articles),
            "sentiment": sentiment,
            "articles": articles,
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"fetch_market_news error: {e}")
        return f"Error fetching market news: {str(e)}"


@tool
async def analyse_news_sentiment(ticker: str) -> str:
    """
    Fetch recent news for a ticker and perform sentiment analysis on the headlines.
    Returns a sentiment score from -1.0 (very bearish) to +1.0 (very bullish).

    Use this tool when the user asks:
    - 'Is the news sentiment for AAPL positive or negative?'
    - 'What's the market sentiment around Tesla?'
    - 'Is NVDA getting positive or negative coverage?'

    Args:
        ticker: Stock ticker symbol

    Returns:
        Sentiment score, label (bullish/neutral/bearish), and signal counts.
    """
    try:
        import asyncio
        loop = asyncio.get_event_loop()

        articles = await loop.run_in_executor(
            None, lambda: _fetch_yf_news(ticker.upper(), max_articles=10)
        )

        if not articles:
            return f"No news found for {ticker.upper()} to analyse sentiment."

        titles = [a["title"] for a in articles]
        sentiment = _score_sentiment(titles)

        output = {
            "ticker": ticker.upper(),
            "headlines_analysed": len(titles),
            "sentiment_score": sentiment["score"],
            "sentiment_label": sentiment["label"],
            "positive_signals": sentiment["positive_signals"],
            "negative_signals": sentiment["negative_signals"],
            "interpretation": (
                f"News sentiment for {ticker.upper()} is {sentiment['label']}. "
                f"Score: {sentiment['score']:.2f} "
                f"({sentiment['positive_signals']} positive vs {sentiment['negative_signals']} negative signals "
                f"across {len(titles)} headlines)."
            ),
            "sample_headlines": titles[:5],
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"analyse_news_sentiment error for {ticker}: {e}")
        return f"Error analysing sentiment for {ticker}: {str(e)}"


@tool
async def fetch_portfolio_news(portfolio_id: str, max_per_ticker: int = 2) -> str:
    """
    Fetch recent news for all tickers in a portfolio.
    Provides a comprehensive view of news affecting the entire portfolio.

    Use this tool when the user asks:
    - 'What's the news across my portfolio?'
    - 'Are there any events affecting my holdings?'
    - 'Give me a news summary for my portfolio'

    Args:
        portfolio_id:    MongoDB portfolio ID
        max_per_ticker:  Max articles per ticker (default: 2 to keep response concise)

    Returns:
        News summary for each holding with per-ticker sentiment.
    """
    try:
        import asyncio
        from app.database.db import get_db
        from app.database import crud

        db = get_db()
        portfolio = await crud.get_portfolio(db, portfolio_id)
        if not portfolio:
            return f"Portfolio {portfolio_id} not found."

        tickers = [h["ticker"] for h in portfolio.get("holdings", [])]
        if not tickers:
            return "Portfolio has no holdings."

        loop = asyncio.get_event_loop()

        # Fetch news for all tickers concurrently
        tasks = [
            loop.run_in_executor(None, lambda t=ticker: _fetch_yf_news(t, max_per_ticker))
            for ticker in tickers
        ]
        all_news = await asyncio.gather(*tasks)

        portfolio_news = {}
        all_titles = []

        for ticker, articles in zip(tickers, all_news):
            titles = [a["title"] for a in articles]
            all_titles.extend(titles)
            portfolio_news[ticker] = {
                "articles": articles,
                "sentiment": _score_sentiment(titles),
            }

        # Overall portfolio sentiment
        overall_sentiment = _score_sentiment(all_titles)

        output = {
            "portfolio_id": portfolio_id,
            "tickers_covered": tickers,
            "overall_sentiment": overall_sentiment,
            "by_ticker": portfolio_news,
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"fetch_portfolio_news error: {e}")
        return f"Error fetching portfolio news: {str(e)}"