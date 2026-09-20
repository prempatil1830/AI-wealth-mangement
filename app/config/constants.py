from enum import Enum


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class AssetClass(str, Enum):
    EQUITY = "equity"
    BOND = "bond"
    CRYPTO = "crypto"
    COMMODITY = "commodity"
    REAL_ESTATE = "real_estate"
    CASH = "cash"


class AgentType(str, Enum):
    PLANNER = "planner"
    FINANCIAL = "financial"
    RISK = "risk"
    PORTFOLIO = "portfolio"
    DOCUMENT_INTELLIGENCE = "document_intelligence"


# Portfolio thresholds
MAX_SINGLE_ASSET_WEIGHT = 0.40   # 40% max in one asset
MIN_DIVERSIFICATION_COUNT = 5
REBALANCE_DRIFT_THRESHOLD = 0.05  # 5% drift triggers rebalance

# Risk thresholds
VAR_CONFIDENCE_LEVEL = 0.95
MAX_DRAWDOWN_ALERT = 0.20         # Alert at 20% drawdown
SHARPE_RATIO_BENCHMARK = 1.0

# Market data
DEFAULT_LOOKBACK_DAYS = 252       # 1 trading year
RISK_FREE_RATE = 0.05             # 5% annualized

# Pagination
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100