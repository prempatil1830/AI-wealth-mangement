"""
risk_service.py
───────────────
Performs quantitative risk analysis on a portfolio.

Metrics computed:
  - Annualised return & volatility
  - Sharpe ratio  (reward per unit of total risk)
  - Sortino ratio (reward per unit of downside risk)
  - Max drawdown  (largest peak-to-trough decline)
  - Value at Risk - VaR  (worst expected 1-day loss at 95% confidence)
  - Conditional VaR/CVaR (average loss in the tail beyond VaR)
  - Beta           (portfolio sensitivity vs benchmark, e.g. SPY)
  - Correlation    (linear relationship with the market)
  - Diversification score

Flow:
  risk_routes → risk_service → market_service (for returns data)
                             → performance_metrics (pure math)
                             → MongoDB via crud (to persist results)
"""

import logging
from datetime import datetime, timezone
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
from app.config.constants import (
    RiskLevel,
    VAR_CONFIDENCE_LEVEL,
    MAX_DRAWDOWN_ALERT,
    SHARPE_RATIO_BENCHMARK,
    RISK_FREE_RATE,
)
from app.models.risk_model import RiskMetrics, RiskAlert, RiskAssessmentResponse

logger = logging.getLogger(__name__)


# ─── Risk level classifier ────────────────────────────────────────────────────

def _classify_risk(volatility: float, max_dd: float, var: float) -> RiskLevel:
    """
    Map quantitative metrics to a human-readable risk level.

    Thresholds (annualised volatility):
      < 10%  → LOW        (bond-like)
      < 20%  → MEDIUM     (balanced)
      < 35%  → HIGH       (equity-heavy)
      ≥ 35%  → VERY_HIGH  (crypto / concentrated)

    We also bump up the level if max drawdown or VaR are severe.
    abs(var) because VaR is expressed as a negative decimal.
    """
    vol = abs(volatility)
    dd = abs(max_dd)
    daily_var = abs(var)

    if vol < 0.10 and dd < 0.15 and daily_var < 0.015:
        return RiskLevel.LOW
    elif vol < 0.20 and dd < 0.25 and daily_var < 0.025:
        return RiskLevel.MEDIUM
    elif vol < 0.35 and dd < 0.45:
        return RiskLevel.HIGH
    else:
        return RiskLevel.VERY_HIGH


# ─── Diversification score ────────────────────────────────────────────────────

def _diversification_score(holdings: list[dict]) -> float:
    """
    Score between 0.0 (fully concentrated) and 1.0 (perfectly diversified).

    Method: Herfindahl-Hirschman Index (HHI) inverted.
      HHI = Σ(weight_i²)
      HHI = 1.0  → single asset (worst diversification)
      HHI = 1/N  → equal weight across N assets (best diversification)

    We map HHI to [0, 1]:
      score = 1 − (HHI − 1/N) / (1 − 1/N)

    For N=1, score is always 0.
    """
    if not holdings:
        return 0.0

    weights = [h.get("weight", 1.0 / len(holdings)) for h in holdings]
    n = len(weights)

    if n == 1:
        return 0.0

    hhi = sum(w ** 2 for w in weights)
    min_hhi = 1.0 / n          # best possible HHI (equal weight)
    max_hhi = 1.0              # worst possible HHI (one asset = 100%)

    if max_hhi == min_hhi:
        return 1.0

    score = 1.0 - (hhi - min_hhi) / (max_hhi - min_hhi)
    return round(max(0.0, min(1.0, score)), 4)


# ─── Portfolio returns aggregation ───────────────────────────────────────────

async def _get_portfolio_returns(
    holdings: list[dict],
    lookback_days: int,
) -> list[float]:
    """
    Compute weighted portfolio daily returns by combining individual
    asset returns according to their portfolio weight.

    Steps:
    1. For each holding, fetch daily returns from market_service
    2. Multiply each return series by the holding's weight
    3. Sum the weighted returns across all holdings for each day

    Why this approach?
    A portfolio's return on day t = Σ(weight_i × return_i_t).
    This correctly captures how much each asset contributes to
    the overall portfolio movement.

    We use the minimum length across all return series so that
    all arrays are aligned (same number of days).
    """
    weight_returns: list[tuple[float, list[float]]] = []

    for holding in holdings:
        ticker = holding["ticker"]
        weight = holding.get("weight", 0.0)
        if weight <= 0:
            continue

        returns = await get_daily_returns(ticker, lookback_days)
        if returns:
            weight_returns.append((weight, returns))

    if not weight_returns:
        return []

    # Align all return series to the shortest length
    min_len = min(len(r) for _, r in weight_returns)
    aligned = [(w, r[-min_len:]) for w, r in weight_returns]

    # Weighted sum across assets for each day
    portfolio_returns = []
    for day_idx in range(min_len):
        daily = sum(w * r[day_idx] for w, r in aligned)
        portfolio_returns.append(daily)

    return portfolio_returns


# ─── Alert generation ────────────────────────────────────────────────────────

def generate_alerts(metrics: RiskMetrics) -> list[RiskAlert]:
    """
    Compare computed metrics against thresholds from constants.py
    and return a list of RiskAlert objects.

    Alert severity levels:
      "info"     → worth watching
      "warning"  → action may be needed
      "critical" → immediate attention required
    """
    alerts: list[RiskAlert] = []
    now = datetime.now(timezone.utc)

    # Max drawdown alert
    if abs(metrics.max_drawdown) >= MAX_DRAWDOWN_ALERT:
        severity = "critical" if abs(metrics.max_drawdown) >= 0.35 else "warning"
        alerts.append(RiskAlert(
            portfolio_id=metrics.portfolio_id,
            alert_type="MAX_DRAWDOWN",
            severity=severity,
            message=f"Portfolio drawdown of {abs(metrics.max_drawdown)*100:.1f}% exceeds threshold.",
            value=metrics.max_drawdown,
            threshold=-MAX_DRAWDOWN_ALERT,
            triggered_at=now,
        ))

    # Low Sharpe ratio
    if metrics.sharpe_ratio < SHARPE_RATIO_BENCHMARK:
        alerts.append(RiskAlert(
            portfolio_id=metrics.portfolio_id,
            alert_type="LOW_SHARPE",
            severity="warning",
            message=f"Sharpe ratio {metrics.sharpe_ratio:.2f} is below benchmark of {SHARPE_RATIO_BENCHMARK}.",
            value=metrics.sharpe_ratio,
            threshold=SHARPE_RATIO_BENCHMARK,
            triggered_at=now,
        ))

    # High volatility (> 30% annualised)
    if metrics.annualized_volatility > 0.30:
        alerts.append(RiskAlert(
            portfolio_id=metrics.portfolio_id,
            alert_type="HIGH_VOLATILITY",
            severity="warning",
            message=f"Annualised volatility {metrics.annualized_volatility*100:.1f}% is high.",
            value=metrics.annualized_volatility,
            threshold=0.30,
            triggered_at=now,
        ))

    # Poor diversification
    if metrics.diversification_score < 0.40:
        alerts.append(RiskAlert(
            portfolio_id=metrics.portfolio_id,
            alert_type="LOW_DIVERSIFICATION",
            severity="info",
            message=f"Diversification score {metrics.diversification_score:.2f} suggests concentration risk.",
            value=metrics.diversification_score,
            threshold=0.40,
            triggered_at=now,
        ))

    return alerts


# ─── Recommendations ─────────────────────────────────────────────────────────

def _generate_recommendations(metrics: RiskMetrics, alerts: list[RiskAlert]) -> list[str]:
    """
    Produce plain-English recommendations based on metrics and alerts.
    These are rule-based; the LangGraph risk_agent will provide deeper
    AI-generated recommendations on top of these.
    """
    recs = []

    if metrics.sharpe_ratio < 0.5:
        recs.append(
            "Consider rebalancing toward higher-quality assets. "
            f"Current Sharpe ratio of {metrics.sharpe_ratio:.2f} indicates poor risk-adjusted returns."
        )

    if abs(metrics.max_drawdown) > 0.25:
        recs.append(
            "The portfolio has experienced significant drawdowns. "
            "Review position sizing and consider adding downside hedges."
        )

    if metrics.diversification_score < 0.40:
        recs.append(
            "Portfolio appears concentrated. "
            "Adding uncorrelated assets (bonds, international equities, commodities) "
            "can reduce overall risk without sacrificing expected return."
        )

    if metrics.beta and metrics.beta > 1.5:
        recs.append(
            f"Portfolio beta of {metrics.beta:.2f} indicates high market sensitivity. "
            "Consider adding low-beta assets to reduce systematic risk."
        )

    if not recs:
        recs.append("Portfolio risk metrics are within acceptable ranges. Continue monitoring.")

    return recs


# ─── Main service entry point ─────────────────────────────────────────────────

async def run_risk_assessment(
    portfolio: dict,
    lookback_days: int = 252,
    benchmark_ticker: str = "SPY",
) -> RiskAssessmentResponse:
    """
    Orchestrate a full risk assessment for a portfolio.

    Steps:
    1. Compute weighted portfolio daily returns
    2. Fetch benchmark (SPY) returns for beta/correlation
    3. Run all quantitative metrics via performance_metrics.py
    4. Classify overall risk level
    5. Generate alerts against thresholds
    6. Generate plain-English recommendations

    Args:
        portfolio:       MongoDB portfolio dict (must have "holdings" with weights)
        lookback_days:   Number of trading days of history to use (default: 1yr)
        benchmark_ticker: Market benchmark ticker for beta/correlation (default: SPY)

    Returns:
        RiskAssessmentResponse containing metrics, alerts, and recommendations.
    """
    portfolio_id = portfolio.get("id", "unknown")
    holdings = portfolio.get("holdings", [])

    logger.info(f"Running risk assessment for portfolio {portfolio_id}, lookback={lookback_days}d")

    # Step 1: Portfolio weighted returns
    port_returns = await _get_portfolio_returns(holdings, lookback_days)
    if not port_returns:
        raise ValueError(f"Could not compute returns for portfolio {portfolio_id}.")

    # Step 2: Benchmark returns for beta/correlation
    benchmark_returns = await get_daily_returns(benchmark_ticker, lookback_days)

    # Align lengths (portfolio may have fewer data points than benchmark)
    min_len = min(len(port_returns), len(benchmark_returns)) if benchmark_returns else len(port_returns)
    port_returns = port_returns[-min_len:]
    benchmark_returns = benchmark_returns[-min_len:] if benchmark_returns else []

    # Step 3: Compute cumulative returns series for drawdown
    # cumulative[t] = Π(1 + r_i) for i in 0..t
    cumulative = []
    cum = 1.0
    for r in port_returns:
        cum *= (1 + r)
        cumulative.append(cum)

    # Step 4: Compute all metrics
    ann_ret = annualized_return(port_returns)
    ann_vol = annualized_volatility(port_returns)
    sharpe = sharpe_ratio(port_returns, RISK_FREE_RATE)
    sortino = sortino_ratio(port_returns, RISK_FREE_RATE)
    mdd = max_drawdown(cumulative)

    # Current drawdown = drawdown from the most recent peak
    peak = max(cumulative)
    current_dd = (cumulative[-1] - peak) / peak if peak > 0 else 0.0

    var95 = value_at_risk(port_returns, VAR_CONFIDENCE_LEVEL)
    cvar95 = conditional_var(port_returns, VAR_CONFIDENCE_LEVEL)

    port_beta = beta(port_returns, benchmark_returns) if benchmark_returns else None
    port_corr = correlation(port_returns, benchmark_returns) if benchmark_returns else None

    div_score = _diversification_score(holdings)
    risk_level = _classify_risk(ann_vol, mdd, var95)

    metrics = RiskMetrics(
        portfolio_id=portfolio_id,
        calculated_at=datetime.now(timezone.utc),
        annualized_return=round(ann_ret, 6),
        annualized_volatility=round(ann_vol, 6),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        max_drawdown=round(mdd, 6),
        current_drawdown=round(current_dd, 6),
        var_95=round(var95, 6),
        cvar_95=round(cvar95, 6),
        beta=round(port_beta, 4) if port_beta else None,
        correlation_to_market=round(port_corr, 4) if port_corr else None,
        diversification_score=div_score,
        risk_level=risk_level,
    )

    # Step 5: Alerts
    alerts = generate_alerts(metrics)

    # Step 6: Recommendations
    recommendations = _generate_recommendations(metrics, alerts)

    logger.info(
        f"Risk assessment complete for {portfolio_id}: "
        f"Sharpe={sharpe:.2f}, VaR95={var95:.4f}, RiskLevel={risk_level}"
    )

    return RiskAssessmentResponse(
        metrics=metrics,
        alerts=alerts,
        recommendations=recommendations,
    )