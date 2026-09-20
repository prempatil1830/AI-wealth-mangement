from pydantic import BaseModel, Field, field_validator
from typing import Optional
from datetime import datetime
from app.config.constants import AssetClass


class Holding(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=50)
    asset_class: AssetClass
    quantity: float = Field(..., gt=0)
    avg_buy_price: float = Field(..., gt=0)
    current_price: Optional[float] = None
    current_value: Optional[float] = None
    weight: Optional[float] = None  # % of total portfolio

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, v: str) -> str:
        return v.upper().strip()


class PortfolioBase(BaseModel):
    user_id: str
    name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = None
    currency: str = "USD"
    holdings: list[Holding] = []


class PortfolioCreate(PortfolioBase):
    pass


class PortfolioFromVault(BaseModel):
    user_id: str
    file_id: str
    name: Optional[str] = None


class PortfolioUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    holdings: Optional[list[Holding]] = None


class PortfolioInDB(PortfolioBase):
    id: str
    total_value: float = 0.0
    total_cost: float = 0.0
    total_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class PortfolioResponse(PortfolioInDB):
    pass


class PortfolioSummary(BaseModel):
    portfolio_id: str
    name: str
    currency: str = "USD"
    total_value: float
    total_pnl: float
    total_pnl_pct: float
    holding_count: int
    last_updated: datetime