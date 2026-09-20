"""
__init__.py  (app/tools/)
──────────────────────────
Central tool registry. Every LangGraph agent imports its tool list from here.

Why a registry?
  LangGraph agents are initialised with a list of tools.
  Keeping tool assignments here (rather than scattered across agent files)
  makes it easy to add, remove, or reassign tools in one place.

Usage in agent files:
  from app.tools import FINANCIAL_TOOLS, RISK_TOOLS, PORTFOLIO_TOOLS

Each agent receives only the tools it needs — this keeps the LLM's
tool-selection decision simpler and reduces the chance of an agent
calling a tool that doesn't belong to its domain.
"""

# ─── LangChain @tool imports ──────────────────────────────────────────────────

from app.tools.market_data_tool import (
    fetch_stock_price,
    fetch_multiple_prices,
    fetch_stock_info,
    fetch_price_history,
    fetch_daily_returns,
)

from app.tools.risk_calculator_tool import (
    calculate_portfolio_risk,
    calculate_var,
    calculate_sharpe,
    compare_to_market,
    get_risk_alerts,
)

from app.tools.portfolio_optimizer_tool import (
    optimize_portfolio_weights,
    get_rebalancing_plan,
    get_portfolio_summary,
    calculate_hypothetical_portfolio,
)

from app.tools.news_tool import (
    fetch_ticker_news,
    fetch_market_news,
    analyse_news_sentiment,
    fetch_portfolio_news,
)

from app.tools.document_loader_tool import (
    load_document,
)

# ─── Utility module imports (not @tool — used by agents/services directly) ────

from app.tools.pdf_parser_tool import (
    parse_pdf_portfolio,
    extract_text_from_pdf,
    extract_tables_from_pdf,
    detect_broker,
    chunk_text_for_rag,
    extract_key_entities_from_text,
)

from app.tools.excel_parser_tool import (
    parse_excel_portfolio,
    load_file as load_excel_file,
    detect_column_schema,
    normalize_holdings,
    validate_tickers,
)

from app.tools.visualization_tool import (
    generate_asset_distribution_chart,
    generate_gain_loss_chart,
    generate_sector_distribution_chart,
    generate_correlation_heatmap,
    generate_portfolio_value_history,
    generate_allocation_treemap,
    generate_risk_return_scatter,
    generate_summary_dashboard,
)

# ─── Per-agent tool lists ─────────────────────────────────────────────────────

# Financial Agent: prices, fundamentals, news
FINANCIAL_TOOLS = [
    fetch_stock_price,
    fetch_multiple_prices,
    fetch_stock_info,
    fetch_price_history,
    fetch_ticker_news,
    fetch_market_news,
    analyse_news_sentiment,
    fetch_portfolio_news,
]

# Risk Agent: risk metrics, VaR, Sharpe, beta, alerts
RISK_TOOLS = [
    calculate_portfolio_risk,
    calculate_var,
    calculate_sharpe,
    compare_to_market,
    get_risk_alerts,
    fetch_daily_returns,
]

# Portfolio Agent: optimisation, rebalancing, summaries
PORTFOLIO_TOOLS = [
    optimize_portfolio_weights,
    get_rebalancing_plan,
    get_portfolio_summary,
    calculate_hypothetical_portfolio,
]

# RAG / Document Agent: document ingestion
RAG_TOOLS = [
    load_document,
]

# Planner Agent: all tools (used for intent routing decisions)
ALL_TOOLS = FINANCIAL_TOOLS + RISK_TOOLS + PORTFOLIO_TOOLS + RAG_TOOLS

# ─── Utility groupings (for service / frontend imports) ──────────────────────

PARSER_UTILS = {
    "pdf": parse_pdf_portfolio,
    "excel": parse_excel_portfolio,
}

VISUALIZATION_UTILS = [
    generate_asset_distribution_chart,
    generate_gain_loss_chart,
    generate_sector_distribution_chart,
    generate_correlation_heatmap,
    generate_portfolio_value_history,
    generate_allocation_treemap,
    generate_risk_return_scatter,
    generate_summary_dashboard,
]

__all__ = [
    # Per-agent tool lists
    "FINANCIAL_TOOLS",
    "RISK_TOOLS",
    "PORTFOLIO_TOOLS",
    "RAG_TOOLS",
    "ALL_TOOLS",
    # Utility groupings
    "PARSER_UTILS",
    "VISUALIZATION_UTILS",
    # Individual LangChain tools
    "fetch_stock_price",
    "fetch_multiple_prices",
    "fetch_stock_info",
    "fetch_price_history",
    "fetch_daily_returns",
    "calculate_portfolio_risk",
    "calculate_var",
    "calculate_sharpe",
    "compare_to_market",
    "get_risk_alerts",
    "optimize_portfolio_weights",
    "get_rebalancing_plan",
    "get_portfolio_summary",
    "calculate_hypothetical_portfolio",
    "fetch_ticker_news",
    "fetch_market_news",
    "analyse_news_sentiment",
    "fetch_portfolio_news",
    "load_document",
    # PDF parser utilities
    "parse_pdf_portfolio",
    "extract_text_from_pdf",
    "extract_tables_from_pdf",
    "detect_broker",
    "chunk_text_for_rag",
    "extract_key_entities_from_text",
    # Excel parser utilities
    "parse_excel_portfolio",
    "load_excel_file",
    "detect_column_schema",
    "normalize_holdings",
    "validate_tickers",
    # Visualization utilities
    "generate_asset_distribution_chart",
    "generate_gain_loss_chart",
    "generate_sector_distribution_chart",
    "generate_correlation_heatmap",
    "generate_portfolio_value_history",
    "generate_allocation_treemap",
    "generate_risk_return_scatter",
    "generate_summary_dashboard",
]
