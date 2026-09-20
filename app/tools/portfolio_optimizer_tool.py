"""
portfolio_optimizer_tool.py
────────────────────────────
LangChain-compatible tools for portfolio optimisation and rebalancing.

These tools are called by the Portfolio Agent inside LangGraph.
They wrap portfolio_service.py functions and return string results
the LLM can interpret and present to the user.

Tools in this file:
  optimize_portfolio_weights  → Markowitz MVO: find optimal weights
  get_rebalancing_plan        → current vs target weights + trades
  get_portfolio_summary       → snapshot of current portfolio state
  calculate_portfolio_metrics → expected return/vol/Sharpe for given weights
"""

import json
import logging
from langchain_core.tools import tool
from app.services.portfolio_service import (
    optimize_portfolio,
    get_rebalance_plan,
)
from app.services.market_service import refresh_portfolio_prices

logger = logging.getLogger(__name__)


@tool
async def optimize_portfolio_weights(
    tickers_csv: str,
    optimization_target: str = "max_sharpe",
    lookback_days: int = 252,
) -> str:
    """
    Run Markowitz Mean-Variance Optimisation (MVO) on a set of tickers.
    Finds the portfolio weights that either maximise the Sharpe ratio
    or minimise volatility, based on historical return data.

    This tool simulates 5,000 random portfolios on the efficient frontier
    and returns the best one for the chosen objective.

    Use this tool when the user asks:
    - 'What is the optimal allocation for AAPL, MSFT, and GOOGL?'
    - 'How should I weight my portfolio for maximum Sharpe ratio?'
    - 'Build me a minimum volatility portfolio with these stocks'
    - 'Optimise my portfolio'

    Args:
        tickers_csv:          Comma-separated tickers, e.g. 'AAPL,MSFT,GOOGL,AMZN'
        optimization_target:  'max_sharpe' (default) or 'min_volatility'
        lookback_days:        Historical window for returns estimation (default: 252)

    Returns:
        Optimal weights, expected return, volatility, and Sharpe ratio.
    """
    try:
        tickers = [t.strip().upper() for t in tickers_csv.split(",") if t.strip()]
        if len(tickers) < 2:
            return "Please provide at least 2 ticker symbols for portfolio optimisation."

        if optimization_target not in ("max_sharpe", "min_volatility"):
            return "optimization_target must be 'max_sharpe' or 'min_volatility'."

        result = await optimize_portfolio(
            tickers=tickers,
            lookback_days=lookback_days,
            optimization_target=optimization_target,
        )

        # Format weights as percentages for readability
        weights_pct = {
            t: f"{w*100:.1f}%"
            for t, w in result["optimal_weights"].items()
        }

        output = {
            "tickers_analysed": result["tickers"],
            "optimization_target": optimization_target,
            "optimal_weights": weights_pct,
            "expected_annual_return_pct": round(result["expected_return"] * 100, 2),
            "expected_annual_volatility_pct": round(result["expected_volatility"] * 100, 2),
            "expected_sharpe_ratio": result["expected_sharpe"],
            "frontier_summary": result["frontier_summary"],
            "alternatives": {
                "max_sharpe_portfolio": {
                    "weights": {
                        t: f"{w*100:.1f}%"
                        for t, w in result["max_sharpe_portfolio"]["weights"].items()
                    },
                    "sharpe": result["max_sharpe_portfolio"]["sharpe"],
                    "return_pct": round(result["max_sharpe_portfolio"]["return"] * 100, 2),
                    "volatility_pct": round(result["max_sharpe_portfolio"]["volatility"] * 100, 2),
                },
                "min_vol_portfolio": {
                    "weights": {
                        t: f"{w*100:.1f}%"
                        for t, w in result["min_vol_portfolio"]["weights"].items()
                    },
                    "sharpe": result["min_vol_portfolio"]["sharpe"],
                    "return_pct": round(result["min_vol_portfolio"]["return"] * 100, 2),
                    "volatility_pct": round(result["min_vol_portfolio"]["volatility"] * 100, 2),
                },
            },
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"optimize_portfolio_weights error: {e}")
        return f"Error running portfolio optimisation: {str(e)}"


@tool
async def get_rebalancing_plan(portfolio_id: str) -> str:
    """
    Generate a rebalancing plan for an existing portfolio.
    Compares current holdings weights to MVO-optimal weights and
    returns the specific trades needed to reach the target allocation.

    Only generates trades where weight drift exceeds 5% to avoid
    excessive trading on minor deviations.

    Use this tool when the user asks:
    - 'Should I rebalance my portfolio?'
    - 'What trades do I need to make to optimise my portfolio?'
    - 'Give me a rebalancing plan'
    - 'How do I move to the optimal allocation?'

    Args:
        portfolio_id: MongoDB portfolio ID string

    Returns:
        List of BUY/SELL trades with current weight, target weight,
        drift, estimated trade value, and estimated shares.
    """
    try:
        from app.database.db import get_db
        from app.database import crud

        db = get_db()
        portfolio = await crud.get_portfolio(db, portfolio_id)
        if not portfolio:
            return f"Portfolio {portfolio_id} not found."

        # Refresh prices first so weights are current
        portfolio = await refresh_portfolio_prices(portfolio)

        plan = await get_rebalance_plan(portfolio)

        if not plan["trades"]:
            return (
                f"No rebalancing needed for portfolio {portfolio_id}. "
                "All holdings are within 5% of their optimal weights."
            )

        output = {
            "portfolio_id": portfolio_id,
            "total_portfolio_value": f"${plan['total_value']:,.2f}",
            "trades_needed": len(plan["trades"]),
            "trades": [
                {
                    "ticker": t["ticker"],
                    "action": t["action"],
                    "current_weight": f"{t['current_weight']*100:.1f}%",
                    "target_weight": f"{t['target_weight']*100:.1f}%",
                    "drift": f"{t['drift']*100:.1f}%",
                    "estimated_trade_value": f"${abs(t['trade_value']):,.2f}",
                    "estimated_shares": t["estimated_shares"],
                }
                for t in plan["trades"]
            ],
            "expected_post_rebalance": plan["expected_improvement"],
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"get_rebalancing_plan error: {e}")
        return f"Error generating rebalancing plan: {str(e)}"


@tool
async def get_portfolio_summary(portfolio_id: str) -> str:
    """
    Retrieve and summarise a portfolio's current holdings with refreshed prices.
    Shows total value, P&L, and a breakdown of each holding's contribution.

    Use this tool when the user asks:
    - 'How is my portfolio doing?'
    - 'Show me my portfolio'
    - 'What's my total portfolio value?'
    - 'What stocks do I own?'

    Args:
        portfolio_id: MongoDB portfolio ID string

    Returns:
        Portfolio summary with total value, P&L, and per-holding breakdown.
    """
    try:
        from app.database.db import get_db
        from app.database import crud

        db = get_db()
        portfolio = await crud.get_portfolio(db, portfolio_id)
        if not portfolio:
            return f"Portfolio {portfolio_id} not found."

        # Refresh prices
        portfolio = await refresh_portfolio_prices(portfolio)

        holdings_summary = []
        for h in portfolio.get("holdings", []):
            cost_basis = h["quantity"] * h["avg_buy_price"]
            current_val = h.get("current_value", cost_basis)
            pnl = current_val - cost_basis
            pnl_pct = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0

            holdings_summary.append({
                "ticker": h["ticker"],
                "asset_class": h.get("asset_class", "equity"),
                "quantity": h["quantity"],
                "avg_buy_price": f"${h['avg_buy_price']:,.2f}",
                "current_price": f"${h.get('current_price', h['avg_buy_price']):,.2f}",
                "current_value": f"${current_val:,.2f}",
                "weight_pct": f"{h.get('weight', 0)*100:.1f}%",
                "unrealised_pnl": f"${pnl:,.2f}",
                "unrealised_pnl_pct": f"{pnl_pct:.2f}%",
            })

        output = {
            "portfolio_id": portfolio_id,
            "portfolio_name": portfolio.get("name"),
            "total_value": f"${portfolio.get('total_value', 0):,.2f}",
            "total_cost": f"${portfolio.get('total_cost', 0):,.2f}",
            "total_unrealised_pnl": f"${portfolio.get('total_pnl', 0):,.2f}",
            "total_unrealised_pnl_pct": f"{portfolio.get('total_pnl_pct', 0):.2f}%",
            "number_of_holdings": len(portfolio.get("holdings", [])),
            "holdings": holdings_summary,
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"get_portfolio_summary error: {e}")
        return f"Error fetching portfolio summary: {str(e)}"


@tool
async def calculate_hypothetical_portfolio(
    tickers_csv: str,
    weights_csv: str,
    lookback_days: int = 252,
) -> str:
    """
    Calculate expected return, volatility, and Sharpe ratio for a
    hypothetical portfolio with user-defined weights.

    Use this tool when the user says:
    - 'If I put 50% in AAPL and 50% in MSFT, what would my risk be?'
    - 'Calculate the Sharpe ratio for this allocation: AAPL 40%, GOOGL 30%, TSLA 30%'
    - 'Evaluate this portfolio mix for me'

    Args:
        tickers_csv: Comma-separated tickers, e.g. 'AAPL,MSFT,GOOGL'
        weights_csv: Comma-separated weights (must sum to ~1.0),
                     e.g. '0.5,0.3,0.2' or '50,30,20' (percentages auto-detected)
        lookback_days: Historical window (default: 252)

    Returns:
        Expected annual return, volatility, and Sharpe ratio for the portfolio.
    """
    try:
        import numpy as np
        from app.services.market_service import get_daily_returns
        from app.utils.performance_metrics import (
            annualized_return, annualized_volatility, sharpe_ratio
        )
        from app.config.constants import RISK_FREE_RATE

        tickers = [t.strip().upper() for t in tickers_csv.split(",") if t.strip()]
        raw_weights = [float(w.strip()) for w in weights_csv.split(",") if w.strip()]

        if len(tickers) != len(raw_weights):
            return "Number of tickers must match number of weights."

        # Auto-detect percentages (e.g. 50,30,20 → 0.50, 0.30, 0.20)
        weights = raw_weights
        if sum(raw_weights) > 1.5:
            weights = [w / 100 for w in raw_weights]

        weight_sum = sum(weights)
        if abs(weight_sum - 1.0) > 0.02:
            return f"Weights must sum to 1.0 (got {weight_sum:.3f}). Please adjust."

        # Fetch returns
        all_returns = []
        valid_tickers = []
        for ticker in tickers:
            returns = await get_daily_returns(ticker, lookback_days)
            if returns:
                all_returns.append(returns)
                valid_tickers.append(ticker)

        if len(valid_tickers) < 2:
            return "Insufficient return data for the provided tickers."

        # Align lengths
        min_len = min(len(r) for r in all_returns)
        aligned = np.array([r[-min_len:] for r in all_returns])  # shape: (n_assets, n_days)
        w = np.array([weights[tickers.index(t)] for t in valid_tickers])

        # Weighted portfolio returns: shape (n_days,)
        port_returns = (w[:, None] * aligned).sum(axis=0).tolist()

        ann_ret = annualized_return(port_returns)
        ann_vol = annualized_volatility(port_returns)
        sharpe = sharpe_ratio(port_returns, RISK_FREE_RATE)

        output = {
            "portfolio_composition": {t: f"{w_i*100:.1f}%" for t, w_i in zip(valid_tickers, w)},
            "lookback_days": min_len,
            "expected_annual_return_pct": round(ann_ret * 100, 2),
            "expected_annual_volatility_pct": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 4),
            "interpretation": (
                "Strong risk-adjusted return." if sharpe > 1.5 else
                "Decent risk-adjusted return." if sharpe > 1.0 else
                "Below-average risk-adjusted return. Consider optimisation."
            ),
        }
        return json.dumps(output, indent=2)
    except Exception as e:
        logger.error(f"calculate_hypothetical_portfolio error: {e}")
        return f"Error evaluating hypothetical portfolio: {str(e)}"