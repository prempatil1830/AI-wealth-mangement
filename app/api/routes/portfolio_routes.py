"""
portfolio_routes.py
───────────────────
REST API endpoints for portfolio management.

Endpoints:
  POST   /                           → create portfolio
  GET    /{portfolio_id}             → get portfolio by ID
  GET    /user/{user_id}             → list all portfolios for a user
  PUT    /{portfolio_id}             → update portfolio
  DELETE /{portfolio_id}             → delete portfolio
  POST   /{portfolio_id}/refresh-prices     → refresh live market prices
  POST   /{portfolio_id}/optimize           → Markowitz MVO optimisation
  POST   /{portfolio_id}/rebalance          → generate rebalancing trade plan
"""

import logging
from fastapi import APIRouter, HTTPException, Depends, Query
from motor.motor_asyncio import AsyncIOMotorDatabase
from app.database.db import get_db
from app.database import crud
from pymongo.errors import DuplicateKeyError
from app.models.portfolio_model import (
    PortfolioCreate,
    PortfolioUpdate,
    PortfolioResponse,
    PortfolioSummary,
    PortfolioFromVault,
)
from fastapi import BackgroundTasks
from app.services.document_analysis_service import (
    save_uploaded_file,
    analyze_document,
    cleanup_file,
)
from app.services.market_service import refresh_portfolio_prices as _refresh_prices
from app.services.portfolio_service import optimize_portfolio, get_rebalance_plan
from bson import ObjectId
from app.api.routes.file_routes import _get_gridfs

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── Create ───────────────────────────────────────────────────────────────────

@router.post("/", response_model=PortfolioResponse, status_code=201)
async def create_portfolio(
    payload: PortfolioCreate,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Create a new portfolio for a user."""
    data = payload.model_dump()

    # Calculate cost basis from initial holdings
    total_cost = sum(
        h["quantity"] * h["avg_buy_price"] for h in data["holdings"]
    )
    data.update({
        "total_value": total_cost,   # Will be refreshed on next price fetch
        "total_cost": total_cost,
        "total_pnl": 0.0,
        "total_pnl_pct": 0.0,
    })

    portfolio = await crud.create_portfolio(db, data)
    return portfolio


@router.post("/from-vault", response_model=PortfolioResponse, status_code=201)
async def create_portfolio_from_vault(
    background_tasks: BackgroundTasks,
    payload: PortfolioFromVault,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Extract holdings from a document in the File Vault, and create a portfolio.
    This uses the Document Intelligence Agent to parse the file.
    """
    # 1. Retrieve file from GridFS
    try:
        doc = await db.uploaded_files.find_one({
            "_id": ObjectId(payload.file_id),
            "user_id": payload.user_id,
        })
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid file ID.")

    if not doc:
        raise HTTPException(status_code=404, detail="File not found in vault.")

    grid_id = doc.get("grid_id")
    fs = _get_gridfs(db)
    try:
        grid_out = await fs.open_download_stream(ObjectId(grid_id))
        file_bytes = await grid_out.read()
    except Exception:
        raise HTTPException(status_code=404, detail="File data not found in storage.")

    filename = doc.get("filename", "vault_document")
    file_path = save_uploaded_file(file_bytes, filename)

    # 2. Schedule cleanup
    background_tasks.add_task(cleanup_file, file_path)

    # 3. Analyze using the core agent
    try:
        # We don't need risk/opt here, we just want the holdings
        result = analyze_document(
            file_path=file_path,
            run_risk_analysis=False,
            run_portfolio_optimization=False
        )
    except Exception as e:
        logger.error(f"File analysis failed: {e}")
        raise HTTPException(status_code=422, detail=f"Failed to parse document: {str(e)}")

    holdings = result.get("holdings", [])
    if not holdings:
        raise HTTPException(
            status_code=422,
            detail="No holdings could be extracted from this document. Ensure it contains a clear table of stocks/tickers."
        )

    # 4. Save as new portfolio
    portfolio_name = payload.name or filename.rsplit(".", 1)[0]
    total_cost = sum((h.get("quantity") or 0) * (h.get("avg_price") or 0) for h in holdings)

    portfolio_data = {
        "user_id": payload.user_id,
        "name": portfolio_name,
        "description": f"Extracted from {filename}",
        "currency": result.get("currency", "USD"),
        "holdings": [
            {
                "ticker": h["ticker"],
                "quantity": h.get("quantity") or 0,
                "avg_buy_price": h.get("avg_price") or 0,
                "asset_class": "equity", # default
            } for h in holdings
        ],
        "total_value": total_cost,
        "total_cost": total_cost,
        "total_pnl": 0.0,
        "total_pnl_pct": 0.0,
    }

    try:
        portfolio = await crud.create_portfolio(db, portfolio_data)
    except DuplicateKeyError:
        raise HTTPException(
            status_code=409,
            detail=f"A portfolio named '{portfolio_name}' already exists. Please pick a different name."
        )

    # 5. Trigger an initial price refresh so the user sees live data immediately
    try:
        updated_fields = await _refresh_prices(portfolio)
        if updated_fields:
            portfolio = await crud.update_portfolio(db, portfolio["id"], updated_fields)
    except Exception as e:
        logger.warning(f"Initial price refresh failed for new portfolio {portfolio['id']}: {e}")

    return portfolio


# ─── Read ─────────────────────────────────────────────────────────────────────

@router.get("/{portfolio_id}", response_model=PortfolioResponse)
async def get_portfolio(
    portfolio_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Get a portfolio by ID."""
    portfolio = await crud.get_portfolio(db, portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    return portfolio


@router.get("/user/{user_id}", response_model=list[PortfolioSummary])
async def get_user_portfolios(
    user_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Get all portfolios for a user."""
    portfolios = await crud.get_portfolios_by_user(db, user_id)
    summaries = []
    for p in portfolios:
        summaries.append(PortfolioSummary(
            portfolio_id=p["id"],
            name=p["name"],
            currency=p.get("currency", "USD"),
            total_value=p.get("total_value", 0.0),
            total_pnl=p.get("total_pnl", 0.0),
            total_pnl_pct=p.get("total_pnl_pct", 0.0),
            holding_count=len(p.get("holdings", [])),
            last_updated=p["updated_at"],
        ))
    return summaries


# ─── Update ───────────────────────────────────────────────────────────────────

@router.put("/{portfolio_id}", response_model=PortfolioResponse)
async def update_portfolio(
    portfolio_id: str,
    payload: PortfolioUpdate,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Update portfolio details or holdings."""
    existing = await crud.get_portfolio(db, portfolio_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    update_data = payload.model_dump(exclude_none=True)

    # Recalculate cost basis if holdings changed
    if "holdings" in update_data:
        total_cost = sum(
            h["quantity"] * h["avg_buy_price"] for h in update_data["holdings"]
        )
        update_data["total_cost"] = total_cost

    updated = await crud.update_portfolio(db, portfolio_id, update_data)
    return updated


# ─── Delete ───────────────────────────────────────────────────────────────────

@router.delete("/{portfolio_id}")
async def delete_portfolio(
    portfolio_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Delete a portfolio."""
    deleted = await crud.delete_portfolio(db, portfolio_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Portfolio not found")
    return {"message": "Portfolio deleted successfully"}


# ─── Refresh Prices ──────────────────────────────────────────────────────────

@router.post("/{portfolio_id}/refresh-prices", response_model=PortfolioResponse)
async def refresh_prices(
    portfolio_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Refresh current market prices for all holdings via yfinance.

    Updates current_price, current_value, weight for each holding and
    recalculates portfolio-level total_value, total_pnl, total_pnl_pct.
    """
    portfolio = await crud.get_portfolio(db, portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    try:
        updated_fields = await _refresh_prices(portfolio)
    except Exception as e:
        logger.error(f"Price refresh failed for {portfolio_id}: {e}")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to fetch market prices: {str(e)}",
        )

    if not updated_fields:
        raise HTTPException(
            status_code=400,
            detail="Portfolio has no holdings to refresh.",
        )

    saved = await crud.update_portfolio(db, portfolio_id, updated_fields)
    return saved


# ─── Portfolio Optimisation ───────────────────────────────────────────────────

@router.post("/{portfolio_id}/optimize")
async def optimize_portfolio_endpoint(
    portfolio_id: str,
    optimization_target: str = Query(
        default="max_sharpe",
        pattern="^(max_sharpe|min_volatility)$",
        description="Optimisation objective: 'max_sharpe' or 'min_volatility'",
    ),
    lookback_days: int = Query(
        default=252,
        ge=60,
        le=1260,
        description="Number of trading days for historical returns (60–1260)",
    ),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Run Markowitz Mean-Variance Optimisation on the portfolio's holdings.

    Returns optimal weights, efficient frontier summary, and the
    max-Sharpe / min-volatility portfolios from Monte Carlo simulation.
    Requires at least 2 holdings with sufficient historical data.
    """
    portfolio = await crud.get_portfolio(db, portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    holdings = portfolio.get("holdings", [])
    if len(holdings) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 holdings are required for optimisation.",
        )

    tickers = [h["ticker"] for h in holdings]

    try:
        result = await optimize_portfolio(
            tickers=tickers,
            lookback_days=lookback_days,
            optimization_target=optimization_target,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Optimisation failed for {portfolio_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Portfolio optimisation failed: {str(e)}",
        )

    return {
        "portfolio_id": portfolio_id,
        "portfolio_name": portfolio.get("name"),
        **result,
    }


# ─── Rebalancing Plan ────────────────────────────────────────────────────────

@router.post("/{portfolio_id}/rebalance")
async def rebalance_portfolio(
    portfolio_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Generate a rebalancing trade plan for the portfolio.

    Compares current portfolio weights to Markowitz-optimal weights and
    returns the buy/sell trades needed to reach the target allocation.
    Holdings must have refreshed prices and weights (call /refresh-prices first).
    """
    portfolio = await crud.get_portfolio(db, portfolio_id)
    if not portfolio:
        raise HTTPException(status_code=404, detail="Portfolio not found")

    holdings = portfolio.get("holdings", [])
    if len(holdings) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 holdings are required for rebalancing.",
        )

    # Verify prices have been refreshed (weights should be set)
    if not all(h.get("weight") for h in holdings):
        raise HTTPException(
            status_code=400,
            detail="Holdings do not have weights. Call /refresh-prices first.",
        )

    try:
        plan = await get_rebalance_plan(portfolio)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Rebalance plan failed for {portfolio_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Rebalancing failed: {str(e)}",
        )

    return plan