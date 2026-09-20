"""
portfolio_service.py
────────────────────
Implements Markowitz Mean-Variance Optimization (MVO) for portfolio construction.

Theory recap:
  Harry Markowitz (1952) showed that for a given level of expected return,
  there exists a portfolio with the MINIMUM possible variance (risk). The set
  of all such portfolios forms the "Efficient Frontier".

  Key insight: combining assets reduces risk through diversification
  (correlation < 1.0 means asset prices don't move in perfect lockstep).

This service:
  1. Fetches historical returns for all candidate tickers
  2. Builds the expected returns vector (μ) and covariance matrix (Σ)
  3. Runs Monte Carlo simulation to find efficient frontier portfolios
  4. Identifies: Max Sharpe portfolio, Min Volatility portfolio
  5. Suggests rebalancing trades to move from current → target weights

Flow:
  portfolio_routes / planner_agent → portfolio_service → market_service
"""

import logging
import numpy as np
from typing import Optional
from app.services.market_service import get_daily_returns, get_current_prices
from app.config.constants import (
    RISK_FREE_RATE,
    MAX_SINGLE_ASSET_WEIGHT,
    MIN_DIVERSIFICATION_COUNT,
    REBALANCE_DRIFT_THRESHOLD,
)

logger = logging.getLogger(__name__)

# Number of random portfolios to simulate on the efficient frontier
N_SIMULATIONS = 5_000


# ─── Returns matrix builder ───────────────────────────────────────────────────

async def _build_returns_matrix(
    tickers: list[str],
    lookback_days: int = 252,
) -> Optional[np.ndarray]:
    """
    Fetch daily returns for each ticker and stack them into a 2D matrix.

    Shape: (trading_days, n_assets)
      - Each ROW is one trading day
      - Each COLUMN is one asset's returns

    Why a matrix?
    NumPy operations (mean, cov) work on the entire matrix at once,
    making covariance computation O(1) regardless of number of assets.

    Returns None if any ticker has insufficient data.
    """
    all_returns = []
    valid_tickers = []

    for ticker in tickers:
        returns = await get_daily_returns(ticker, lookback_days)
        if len(returns) < 60:   # Need at least 60 trading days
            logger.warning(f"Insufficient data for {ticker} ({len(returns)} days). Skipping.")
            continue
        all_returns.append(returns)
        valid_tickers.append(ticker)

    if len(valid_tickers) < 2:
        logger.error("Need at least 2 valid tickers for optimization.")
        return None, valid_tickers

    # Align all series to the same length (shortest)
    min_len = min(len(r) for r in all_returns)
    aligned = [r[-min_len:] for r in all_returns]

    # Stack: rows=days, cols=assets
    matrix = np.array(aligned).T   # shape: (min_len, n_assets)
    return matrix, valid_tickers


# ─── Expected returns & covariance ───────────────────────────────────────────

def _compute_statistics(
    returns_matrix: np.ndarray,
    trading_days: int = 252,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute expected returns vector (μ) and annualised covariance matrix (Σ).

    μ (mu):
      Mean daily return for each asset, scaled to annual.
      μ_i = mean(daily_returns_i) × 252

    Σ (sigma / covariance matrix):
      Measures how each pair of assets moves together.
      Σ_ij > 0 → assets i and j tend to move in the same direction
      Σ_ij < 0 → assets i and j tend to move in opposite directions (good for diversification)
      Σ_ii    → variance of asset i (diagonal)

      np.cov(returns_matrix.T):
        .T transposes so shape = (n_assets, trading_days), which is what np.cov expects
        (each ROW = one variable's observations).
      Multiply by 252 to annualise (variance scales linearly with time).

    Returns:
        mu:    shape (n_assets,)
        cov:   shape (n_assets, n_assets)
    """
    mu = np.mean(returns_matrix, axis=0) * trading_days
    cov = np.cov(returns_matrix.T) * trading_days
    return mu, cov


# ─── Portfolio metric functions ───────────────────────────────────────────────

def _portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    """
    Expected portfolio return = dot product of weights and asset returns.
    w · μ = Σ(w_i × μ_i)
    """
    return float(np.dot(weights, mu))


def _portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """
    Portfolio volatility = √(wᵀ Σ w)

    This is the core of Markowitz theory:
    - wᵀ Σ w captures both individual asset variances AND pairwise covariances
    - Low correlations between assets reduce the result (diversification benefit)
    - sqrt() converts variance to standard deviation (same units as returns)
    """
    variance = np.dot(weights.T, np.dot(cov, weights))
    return float(np.sqrt(max(variance, 0)))  # max(., 0) guards against floating point negatives


def _portfolio_sharpe(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free: float = RISK_FREE_RATE,
) -> float:
    """
    Sharpe ratio = (portfolio_return - risk_free_rate) / portfolio_volatility

    The Sharpe ratio measures how much excess return you earn per unit of risk.
    Sharpe > 1.0 is generally considered good.
    """
    ret = _portfolio_return(weights, mu)
    vol = _portfolio_volatility(weights, cov)
    if vol == 0:
        return 0.0
    return (ret - risk_free) / vol


# ─── Monte Carlo simulation ───────────────────────────────────────────────────

def _monte_carlo_frontier(
    mu: np.ndarray,
    cov: np.ndarray,
    n_assets: int,
    n_simulations: int = N_SIMULATIONS,
) -> list[dict]:
    """
    Generate N random portfolios to approximate the efficient frontier.

    Method:
    1. For each simulation, draw N random weights from a uniform distribution
    2. Normalise weights to sum to 1.0 (simplex projection)
    3. Apply MAX_SINGLE_ASSET_WEIGHT cap to prevent extreme concentration
    4. Compute return, volatility, and Sharpe for that weight combination

    Why Monte Carlo (not analytical optimisation)?
    - Analytical MVO requires solving a quadratic program with constraints
    - Monte Carlo is simpler to implement, transparent, and works well for
      portfolios up to ~20 assets with N=5000 simulations
    - For production, you'd replace this with scipy.optimize.minimize

    Returns:
        List of dicts: [{"weights": [...], "return": x, "volatility": x, "sharpe": x}]
    """
    results = []
    rng = np.random.default_rng(seed=42)   # Fixed seed for reproducibility

    for _ in range(n_simulations):
        # Step 1: Random weights
        raw = rng.uniform(0, 1, n_assets)

        # Step 2: Normalise to sum = 1
        weights = raw / raw.sum()

        # Step 3: Cap any weight exceeding MAX_SINGLE_ASSET_WEIGHT
        # If a weight is capped, redistribute the excess proportionally
        for _ in range(10):    # Iterate until all constraints satisfied
            over = weights > MAX_SINGLE_ASSET_WEIGHT
            if not over.any():
                break
            weights[over] = MAX_SINGLE_ASSET_WEIGHT
            remaining = 1.0 - weights[over].sum()
            under = ~over
            if under.any() and weights[under].sum() > 0:
                weights[under] = weights[under] / weights[under].sum() * remaining

        results.append({
            "weights": weights.tolist(),
            "return": _portfolio_return(weights, mu),
            "volatility": _portfolio_volatility(weights, cov),
            "sharpe": _portfolio_sharpe(weights, mu, cov),
        })

    return results


# ─── Rebalancing logic ────────────────────────────────────────────────────────

def _compute_rebalance_trades(
    current_holdings: list[dict],
    target_weights: dict[str, float],
    total_value: float,
) -> list[dict]:
    """
    Compute buy/sell trades needed to move from current weights → target weights.

    For each ticker:
      current_value  = current_weight × total_value
      target_value   = target_weight  × total_value
      trade_value    = target_value − current_value

    Positive trade_value → BUY (we're underweight)
    Negative trade_value → SELL (we're overweight)

    Only generates trades where drift > REBALANCE_DRIFT_THRESHOLD (5%)
    to avoid excessive trading on minor deviations.
    """
    trades = []
    current_map = {h["ticker"]: h for h in current_holdings}

    for ticker, target_w in target_weights.items():
        current_h = current_map.get(ticker)
        current_w = current_h.get("weight", 0.0) if current_h else 0.0
        drift = abs(target_w - current_w)

        if drift < REBALANCE_DRIFT_THRESHOLD:
            continue    # Within acceptable range, no trade needed

        current_val = current_w * total_value
        target_val = target_w * total_value
        trade_val = target_val - current_val

        current_price = current_h.get("current_price", 1.0) if current_h else 1.0
        shares = trade_val / current_price if current_price > 0 else 0.0

        trades.append({
            "ticker": ticker,
            "action": "BUY" if trade_val > 0 else "SELL",
            "current_weight": round(current_w, 4),
            "target_weight": round(target_w, 4),
            "drift": round(drift, 4),
            "trade_value": round(trade_val, 2),
            "estimated_shares": round(abs(shares), 4),
        })

    return sorted(trades, key=lambda x: abs(x["drift"]), reverse=True)


# ─── Main optimisation entry point ────────────────────────────────────────────

async def optimize_portfolio(
    tickers: list[str],
    lookback_days: int = 252,
    optimization_target: str = "max_sharpe",
) -> dict:
    """
    Run Markowitz MVO and return the optimal portfolio weights.

    Args:
        tickers:              List of ticker symbols to consider
        lookback_days:        Historical window for returns estimation
        optimization_target:  "max_sharpe" | "min_volatility"

    Returns dict with:
        - optimal_weights:   {ticker: weight}
        - expected_return:   annualised expected return
        - expected_volatility: annualised volatility
        - expected_sharpe:   Sharpe ratio
        - frontier_summary:  stats on all simulated portfolios
        - max_sharpe_portfolio:  best Sharpe portfolio from simulation
        - min_vol_portfolio:     lowest volatility portfolio from simulation
    """
    if len(tickers) < MIN_DIVERSIFICATION_COUNT:
        logger.warning(f"Only {len(tickers)} tickers provided. Recommend ≥ {MIN_DIVERSIFICATION_COUNT}.")

    # Step 1: Build returns matrix
    returns_matrix, valid_tickers = await _build_returns_matrix(tickers, lookback_days)
    if returns_matrix is None or len(valid_tickers) < 2:
        raise ValueError("Insufficient data to run portfolio optimization.")

    n_assets = len(valid_tickers)
    logger.info(f"Optimising portfolio with {n_assets} assets over {lookback_days} trading days.")

    # Step 2: Expected returns and covariance
    mu, cov = _compute_statistics(returns_matrix)

    # Step 3: Monte Carlo simulation
    simulations = _monte_carlo_frontier(mu, cov, n_assets)

    # Step 4: Find optimal portfolios
    max_sharpe_sim = max(simulations, key=lambda x: x["sharpe"])
    min_vol_sim = min(simulations, key=lambda x: x["volatility"])

    # Select target based on optimization_target
    target_sim = max_sharpe_sim if optimization_target == "max_sharpe" else min_vol_sim
    optimal_weights = dict(zip(valid_tickers, target_sim["weights"]))

    # Step 5: Frontier summary stats
    returns_arr = [s["return"] for s in simulations]
    vols_arr = [s["volatility"] for s in simulations]
    sharpes_arr = [s["sharpe"] for s in simulations]

    logger.info(
        f"Optimization complete. Target={optimization_target}, "
        f"Sharpe={target_sim['sharpe']:.3f}, Vol={target_sim['volatility']:.3f}"
    )

    return {
        "tickers": valid_tickers,
        "optimal_weights": optimal_weights,
        "expected_return": round(target_sim["return"], 6),
        "expected_volatility": round(target_sim["volatility"], 6),
        "expected_sharpe": round(target_sim["sharpe"], 4),
        "optimization_target": optimization_target,
        "max_sharpe_portfolio": {
            "weights": dict(zip(valid_tickers, max_sharpe_sim["weights"])),
            "return": round(max_sharpe_sim["return"], 6),
            "volatility": round(max_sharpe_sim["volatility"], 6),
            "sharpe": round(max_sharpe_sim["sharpe"], 4),
        },
        "min_vol_portfolio": {
            "weights": dict(zip(valid_tickers, min_vol_sim["weights"])),
            "return": round(min_vol_sim["return"], 6),
            "volatility": round(min_vol_sim["volatility"], 6),
            "sharpe": round(min_vol_sim["sharpe"], 4),
        },
        "frontier_summary": {
            "n_simulations": len(simulations),
            "return_range": [round(min(returns_arr), 4), round(max(returns_arr), 4)],
            "volatility_range": [round(min(vols_arr), 4), round(max(vols_arr), 4)],
            "sharpe_range": [round(min(sharpes_arr), 4), round(max(sharpes_arr), 4)],
        },
    }


async def get_rebalance_plan(portfolio: dict) -> dict:
    """
    Compare current portfolio weights to the MVO-optimal weights
    and generate a rebalancing trade plan.

    Steps:
    1. Extract tickers from current holdings
    2. Run optimize_portfolio() to get target weights
    3. Compute required trades to reach target
    4. Return structured plan with trades and rationale

    Args:
        portfolio: MongoDB portfolio dict with refreshed prices and weights.
    """
    holdings = portfolio.get("holdings", [])
    if not holdings:
        raise ValueError("Portfolio has no holdings to rebalance.")

    tickers = [h["ticker"] for h in holdings]
    total_value = portfolio.get("total_value", 0.0)

    if total_value <= 0:
        raise ValueError("Portfolio has no value. Refresh prices first.")

    # Run optimisation
    result = await optimize_portfolio(tickers, optimization_target="max_sharpe")
    target_weights = result["optimal_weights"]

    # Compute trades
    trades = _compute_rebalance_trades(holdings, target_weights, total_value)

    return {
        "portfolio_id": portfolio.get("id"),
        "total_value": total_value,
        "current_weights": {h["ticker"]: h.get("weight", 0.0) for h in holdings},
        "target_weights": target_weights,
        "trades": trades,
        "expected_improvement": {
            "current_sharpe": "run risk_service to get current Sharpe",
            "target_sharpe": round(result["expected_sharpe"], 4),
            "target_return": round(result["expected_return"] * 100, 2),
            "target_volatility": round(result["expected_volatility"] * 100, 2),
        },
    }