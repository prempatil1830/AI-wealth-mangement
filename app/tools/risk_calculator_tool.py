"""
risk_calculator_tool.py
────────────────────────
LangChain-compatible tools for portfolio risk analysis.

These tools are called by the Risk Agent inside LangGraph.
Each tool wraps a specific capability from risk_service.py and
returns a plain string the LLM can interpret and explain to the user.

Tool hierarchy for the Risk Agent:
  calculate_portfolio_risk     → full risk assessment (main tool)
  calculate_var                → isolated VaR for a single ticker
  calculate_sharpe             → isolated Sharpe for a single ticker
  get_risk_alerts              → fetch stored alerts from DB
  compare_portfolio_to_market  → beta + correlation analysis
"""

import json
import logging
import numpy as np
from langchain_core.tools import tool
from app.services.market_service import get_daily_returns
from app.utils.performance_metrics import (
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    value_at_risk,
    conditional_var,
    beta,
    correlation,
)
from app.config.constants import RISK_FREE_RATE, VAR_CONFIDENCE_LEVEL

logger = logging.getLogger(__name__)


@tool
async def calculate_portfolio_risk(portfolio_id: str) -> str:
    """
    Run a full quantitative risk assessment on a portfolio stored in the database.
    Computes Sharpe ratio, Sortino ratio, Value at Risk (VaR), max drawdown,
    annualised volatility, beta, and diversification score.

    Use this tool when the user asks:
    - 'How risky is my portfolio?'
    - 'What is my portfolio's Sharpe ratio?'
    - 'Run a risk analysis on my portfolio'
    - 'What's my VaR?'

    Args:
        portfolio_id: MongoDB portfolio ID string

    Returns:
        JSON string with full risk metrics and risk level classification.
    """
    try:
        # Import here to avoid circular imports at module load time
        from app.database.db import get_db
        from app.database import crud
        from app.services.risk_service import run_risk_assessment

        db = get_db()
        portfolio = await crud.get_portfolio(db, portfolio_id)
        if not portfolio:
            return f"Portfolio {portfolio_id} not found."

        result = await run_risk_assessment(portfolio)
        m = result.metrics

        # Format into LLM-readable structure
        output = {
            "portfolio_id": portfolio_id,
            "risk_level": m.risk_level,
            "annualized_return_pct": round(m.annualized_return * 100, 2),
            "annualized_volatility_pct": round(m.annualized_volatility * 100, 2),
            "sharpe_ratio": m.sharpe_ratio,
            "sortino_ratio": m.sortino_ratio,
            "max_drawdown_pct": round(m.max_drawdown * 100, 2),
            "current_drawdown_pct": round(m.current_drawdown * 100, 2),
            "var_95_daily_pct": round(m.var_95 * 100, 2),
            "cvar_95_daily_pct": round(m.cvar_95 * 100, 2),
            "beta": m.beta,
            "correlation_to_market": m.correlation_to_market,
            "diversification_score": m.diversification_score,
            "alerts_count": len(result.alerts),
            "alerts": [a.message for a in result.alerts],
            "recommendations": result.recommendations,
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"calculate_portfolio_risk error: {e}")
        return f"Error calculating portfolio risk: {str(e)}"


@tool
async def calculate_var(ticker: str, lookback_days: int = 252) -> str:
    """
    Calculate Value at Risk (VaR) and Conditional VaR (CVaR/Expected Shortfall)
    for a single stock at 95% confidence level.

    VaR interpretation:
      'There is a 5% chance of losing more than X% in a single day.'

    CVaR interpretation:
      'On the worst 5% of days, the average loss is X%.'

    Use this tool when the user asks:
    - 'What is the VaR of AAPL?'
    - 'How much could I lose on Tesla in a bad day?'
    - 'What's the expected shortfall for NVDA?'

    Args:
        ticker:        Stock ticker symbol
        lookback_days: Historical window to estimate risk (default: 252 = 1yr)

    Returns:
        VaR and CVaR values with plain-English interpretation.
    """
    try:
        returns = await get_daily_returns(ticker.upper(), lookback_days)
        if not returns:
            return f"Insufficient return data for {ticker}."

        var95 = value_at_risk(returns, VAR_CONFIDENCE_LEVEL)
        cvar95 = conditional_var(returns, VAR_CONFIDENCE_LEVEL)

        result = {
            "ticker": ticker.upper(),
            "confidence_level": "95%",
            "lookback_days": len(returns),
            "var_95_daily_pct": round(var95 * 100, 3),
            "cvar_95_daily_pct": round(cvar95 * 100, 3),
            "interpretation": {
                "var": (
                    f"On 95% of trading days, {ticker.upper()} losses will NOT exceed "
                    f"{abs(var95)*100:.2f}% in a single day."
                ),
                "cvar": (
                    f"On the worst 5% of days, the average loss for {ticker.upper()} "
                    f"is {abs(cvar95)*100:.2f}% per day."
                ),
            },
        }
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"calculate_var error for {ticker}: {e}")
        return f"Error calculating VaR for {ticker}: {str(e)}"


@tool
async def calculate_sharpe(ticker: str, lookback_days: int = 252) -> str:
    """
    Calculate the Sharpe ratio, Sortino ratio, and annualised return/volatility
    for a single stock ticker.

    Sharpe ratio:
      Measures risk-adjusted return. Higher is better.
      < 0:    Negative returns (bad)
      0–1:    Suboptimal risk-adjusted return
      1–2:    Good
      > 2:    Excellent (rare in practice)

    Sortino ratio:
      Like Sharpe, but only penalises DOWNSIDE volatility.
      More relevant for assets with asymmetric return distributions.

    Use this tool when the user asks:
    - 'What is the Sharpe ratio of AAPL?'
    - 'Is TSLA giving good risk-adjusted returns?'
    - 'Compare the Sharpe ratios of MSFT and GOOGL'

    Args:
        ticker:        Stock ticker symbol
        lookback_days: Historical window (default: 252 = 1yr)

    Returns:
        Sharpe ratio, Sortino ratio, return, and volatility with interpretation.
    """
    try:
        returns = await get_daily_returns(ticker.upper(), lookback_days)
        if not returns:
            return f"Insufficient return data for {ticker}."

        ann_ret = annualized_return(returns)
        ann_vol = annualized_volatility(returns)
        sharpe = sharpe_ratio(returns, RISK_FREE_RATE)
        sortino = sortino_ratio(returns, RISK_FREE_RATE)

        # Interpret Sharpe
        if sharpe < 0:
            interpretation = "Poor — negative risk-adjusted returns."
        elif sharpe < 1:
            interpretation = "Below average — returns don't adequately compensate for risk."
        elif sharpe < 2:
            interpretation = "Good — solid risk-adjusted performance."
        else:
            interpretation = "Excellent — strong risk-adjusted returns."

        result = {
            "ticker": ticker.upper(),
            "lookback_days": len(returns),
            "risk_free_rate_pct": round(RISK_FREE_RATE * 100, 2),
            "annualized_return_pct": round(ann_ret * 100, 2),
            "annualized_volatility_pct": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "interpretation": interpretation,
        }
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"calculate_sharpe error for {ticker}: {e}")
        return f"Error calculating Sharpe for {ticker}: {str(e)}"


@tool
async def compare_to_market(ticker: str, benchmark: str = "SPY", lookback_days: int = 252) -> str:
    """
    Compute beta and correlation of a stock relative to a market benchmark (default: SPY).

    Beta interpretation:
      Beta = 1.0  → moves in line with the market
      Beta > 1.0  → more volatile than market (amplified moves)
      Beta < 1.0  → less volatile than market (defensive)
      Beta < 0    → moves opposite to market (rare)

    Correlation:
      +1.0 → perfect positive correlation
       0.0 → no linear relationship
      -1.0 → perfect negative correlation (ideal hedge)

    Use this tool when the user asks:
    - 'What is the beta of NVDA?'
    - 'How correlated is AAPL with the S&P 500?'
    - 'Is TSLA a defensive or aggressive stock?'

    Args:
        ticker:        Stock ticker to analyse
        benchmark:     Market benchmark ticker (default: 'SPY' = S&P 500 ETF)
        lookback_days: Historical window (default: 252 = 1yr)

    Returns:
        Beta, correlation, and plain-English interpretation.
    """
    try:
        stock_returns = await get_daily_returns(ticker.upper(), lookback_days)
        market_returns = await get_daily_returns(benchmark.upper(), lookback_days)

        if not stock_returns or not market_returns:
            return f"Insufficient data for {ticker} or {benchmark}."

        # Align lengths
        min_len = min(len(stock_returns), len(market_returns))
        stock_returns = stock_returns[-min_len:]
        market_returns = market_returns[-min_len:]

        b = beta(stock_returns, market_returns)
        corr = correlation(stock_returns, market_returns)

        # Beta interpretation
        if b > 1.5:
            beta_label = "Very aggressive — amplifies market moves significantly."
        elif b > 1.0:
            beta_label = "Aggressive — moves more than the market."
        elif b > 0.5:
            beta_label = "Moderate — moves somewhat with the market."
        elif b > 0:
            beta_label = "Defensive — low market sensitivity."
        else:
            beta_label = "Inverse — tends to move opposite the market."

        result = {
            "ticker": ticker.upper(),
            "benchmark": benchmark.upper(),
            "lookback_days": min_len,
            "beta": round(b, 4),
            "correlation": round(corr, 4),
            "beta_interpretation": beta_label,
            "correlation_interpretation": (
                "Strong positive correlation — moves closely with market."
                if corr > 0.7 else
                "Moderate correlation." if corr > 0.4 else
                "Low correlation — good diversifier."
            ),
        }
        return json.dumps(result, indent=2)
    except Exception as e:
        logger.error(f"compare_to_market error: {e}")
        return f"Error comparing {ticker} to {benchmark}: {str(e)}"


@tool
async def get_risk_alerts(portfolio_id: str) -> str:
    """
    Retrieve the latest risk alerts for a portfolio from the database.
    Alerts are generated during risk assessment and flag metrics that
    exceed configured thresholds (e.g. drawdown > 20%, Sharpe < 1.0).

    Use this tool when the user asks:
    - 'Are there any risk warnings for my portfolio?'
    - 'Show me risk alerts'
    - 'Is anything wrong with my portfolio?'

    Args:
        portfolio_id: MongoDB portfolio ID string

    Returns:
        List of active risk alerts with severity and messages.
    """
    try:
        from app.database.db import get_db
        from app.database import crud
        from app.services.risk_service import generate_alerts
        from app.models.risk_model import RiskMetrics

        db = get_db()
        metrics_data = await crud.get_latest_risk_metrics(db, portfolio_id)
        if not metrics_data:
            return (
                f"No risk metrics found for portfolio {portfolio_id}. "
                "Run a risk assessment first using calculate_portfolio_risk."
            )

        metrics = RiskMetrics(**metrics_data)
        alerts = generate_alerts(metrics)

        if not alerts:
            return f"No active risk alerts for portfolio {portfolio_id}. All metrics within acceptable ranges."

        output = {
            "portfolio_id": portfolio_id,
            "alert_count": len(alerts),
            "alerts": [
                {
                    "type": a.alert_type,
                    "severity": a.severity,
                    "message": a.message,
                    "value": a.value,
                    "threshold": a.threshold,
                }
                for a in alerts
            ],
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"get_risk_alerts error: {e}")
        return f"Error fetching risk alerts: {str(e)}"