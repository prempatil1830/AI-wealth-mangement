from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from app.config.constants import RiskLevel


class RiskMetrics(BaseModel):
    portfolio_id: str
    calculated_at: datetime

    # Return metrics
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float

    # Drawdown
    max_drawdown: float
    current_drawdown: float

    # Value at Risk
    var_95: float         # 1-day VaR at 95% confidence
    cvar_95: float        # Conditional VaR (Expected Shortfall)

    # Diversification
    beta: Optional[float] = None
    correlation_to_market: Optional[float] = None
    diversification_score: float = Field(..., ge=0.0, le=1.0)

    # Overall risk level
    risk_level: RiskLevel


class RiskAlert(BaseModel):
    portfolio_id: str
    alert_type: str
    severity: str         # "info" | "warning" | "critical"
    message: str
    value: float
    threshold: float
    triggered_at: datetime


class RiskAssessmentRequest(BaseModel):
    portfolio_id: str
    lookback_days: int = Field(default=252, ge=30, le=1260)
    benchmark_ticker: str = "SPY"


class RiskAssessmentResponse(BaseModel):
    metrics: RiskMetrics
    alerts: list[RiskAlert]
    recommendations: list[str]