"""
performance_metrics.py
──────────────────────
Core mathematical functions for computing portfolio risk and return metrics.
All functions expect a list of daily percentage returns (floats).
"""

import numpy as np

TRADING_DAYS_PER_YEAR = 252

def _clean_returns(returns: list[float]) -> np.ndarray:
    arr = np.array(returns)
    return arr[~np.isnan(arr)]

def annualized_return(returns: list[float]) -> float:
    """Compute geometric annualized return."""
    arr = _clean_returns(returns)
    if len(arr) == 0:
        return 0.0
    cum_return = np.prod(1 + arr)
    return float(cum_return ** (TRADING_DAYS_PER_YEAR / len(arr)) - 1)

def annualized_volatility(returns: list[float]) -> float:
    """Compute annualized volatility (standard deviation of daily returns)."""
    arr = _clean_returns(returns)
    if len(arr) < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))

def sharpe_ratio(returns: list[float], risk_free_rate: float = 0.02) -> float:
    """Compute annualized Sharpe ratio."""
    ann_ret = annualized_return(returns)
    ann_vol = annualized_volatility(returns)
    if ann_vol == 0:
        return 0.0
    return float((ann_ret - risk_free_rate) / ann_vol)

def sortino_ratio(returns: list[float], risk_free_rate: float = 0.02) -> float:
    """Compute annualized Sortino ratio (using downside volatility)."""
    arr = _clean_returns(returns)
    if len(arr) < 2:
        return 0.0
    ann_ret = annualized_return(returns)
    
    # Calculate downside deviations relative to the target return
    target_daily_rfr = risk_free_rate / TRADING_DAYS_PER_YEAR
    downside_deviations = arr - target_daily_rfr
    
    # Keep only negative deviations (where return < target)
    downside_deviations = np.minimum(downside_deviations, 0.0)
    
    # Standard Sortino considers the expected value over *all* periods
    downside_variance = np.mean(downside_deviations**2)
    if downside_variance == 0:
        return float('inf') if ann_ret > risk_free_rate else 0.0
        
    downside_vol = np.sqrt(downside_variance) * np.sqrt(TRADING_DAYS_PER_YEAR)
    return float((ann_ret - risk_free_rate) / downside_vol)

def max_drawdown(returns: list[float]) -> float:
    """Compute maximum drawdown from peak."""
    arr = _clean_returns(returns)
    if len(arr) == 0:
        return 0.0
    
    cum_returns = np.cumprod(1 + arr)
    running_max = np.maximum.accumulate(cum_returns)
    
    # Avoid division by zero
    running_max = np.where(running_max == 0, 1e-8, running_max)
    drawdowns = (cum_returns - running_max) / running_max
    
    return float(abs(drawdowns.min()))

def value_at_risk(returns: list[float], confidence_level: float = 0.95) -> float:
    """Compute historical Value at Risk (VaR)."""
    arr = _clean_returns(returns)
    if len(arr) == 0:
        return 0.0
    percentile = (1 - confidence_level) * 100
    return float(np.percentile(arr, percentile))

def conditional_var(returns: list[float], confidence_level: float = 0.95) -> float:
    """Compute Conditional VaR (Expected Shortfall)."""
    arr = _clean_returns(returns)
    if len(arr) == 0:
        return 0.0
    var = value_at_risk(returns, confidence_level)
    tail_losses = arr[arr <= var]
    if len(tail_losses) == 0:
        return float(var)
    return float(np.mean(tail_losses))

def _align_and_clean_pairs(asset_returns: list[float], bench_returns: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Helper to align two arrays and remove NaNs concurrently from both."""
    min_len = min(len(asset_returns), len(bench_returns))
    if min_len == 0:
        return np.array([]), np.array([])
    a = np.array(asset_returns)[-min_len:]
    b = np.array(bench_returns)[-min_len:]
    mask = ~np.isnan(a) & ~np.isnan(b)
    return a[mask], b[mask]

def beta(asset_returns: list[float], bench_returns: list[float]) -> float:
    """Compute beta of asset relative to benchmark."""
    a, b = _align_and_clean_pairs(asset_returns, bench_returns)
    if len(a) < 2:
        return 1.0
        
    cov_matrix = np.cov(a, b)
    if np.allclose(cov_matrix[1, 1], 0):
        return 1.0
    return float(cov_matrix[0, 1] / cov_matrix[1, 1])

def correlation(asset_returns: list[float], bench_returns: list[float]) -> float:
    """Compute Pearson correlation coefficient."""
    a, b = _align_and_clean_pairs(asset_returns, bench_returns)
    if len(a) < 2:
        return 0.0
        
    corr_matrix = np.corrcoef(a, b)
    return float(corr_matrix[0, 1])
