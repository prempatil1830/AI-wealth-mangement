import logging
from datetime import datetime, timezone
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional, Any
from fastapi import HTTPException

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _serialize(doc: dict) -> dict:
    """Convert ObjectId to string for Pydantic compatibility."""
    if doc and "_id" in doc:
        doc["id"] = str(doc.pop("_id"))
    return doc


# ─── Users ────────────────────────────────────────────────────────────────────

async def create_user(db: AsyncIOMotorDatabase, data: dict) -> dict:
    data["created_at"] = data["updated_at"] = _now()
    try:
        result = await db.users.insert_one(data)
    except Exception as e:
        from pymongo.errors import DuplicateKeyError
        if isinstance(e, DuplicateKeyError):
            raise HTTPException(status_code=400, detail="User with this email or user_id already exists.")
        raise
    data["id"] = str(result.inserted_id)
    return data


async def get_user_by_id(db: AsyncIOMotorDatabase, user_id: str) -> Optional[dict]:
    doc = await db.users.find_one({"_id": ObjectId(user_id)})
    return _serialize(doc) if doc else None


async def get_user_by_email(db: AsyncIOMotorDatabase, email: str) -> Optional[dict]:
    doc = await db.users.find_one({"email": email})
    return _serialize(doc) if doc else None


async def update_user(db: AsyncIOMotorDatabase, user_id: str, data: dict) -> Optional[dict]:
    data["updated_at"] = _now()
    result = await db.users.find_one_and_update(
        {"_id": ObjectId(user_id)},
        {"$set": data},
        return_document=True,
    )
    return _serialize(result) if result else None


# ─── Portfolios ───────────────────────────────────────────────────────────────

async def create_portfolio(db: AsyncIOMotorDatabase, data: dict) -> dict:
    data["created_at"] = data["updated_at"] = _now()
    result = await db.portfolios.insert_one(data)
    data["id"] = str(result.inserted_id)
    return data


async def get_portfolio(db: AsyncIOMotorDatabase, portfolio_id: str) -> Optional[dict]:
    doc = await db.portfolios.find_one({"_id": ObjectId(portfolio_id)})
    return _serialize(doc) if doc else None


async def get_portfolios_by_user(db: AsyncIOMotorDatabase, user_id: str) -> list[dict]:
    cursor = db.portfolios.find({"user_id": user_id}).sort("updated_at", -1)
    return [_serialize(doc) async for doc in cursor]


async def update_portfolio(db: AsyncIOMotorDatabase, portfolio_id: str, data: dict) -> Optional[dict]:
    data["updated_at"] = _now()
    result = await db.portfolios.find_one_and_update(
        {"_id": ObjectId(portfolio_id)},
        {"$set": data},
        return_document=True,
    )
    return _serialize(result) if result else None


async def delete_portfolio(db: AsyncIOMotorDatabase, portfolio_id: str) -> bool:
    result = await db.portfolios.delete_one({"_id": ObjectId(portfolio_id)})
    return result.deleted_count > 0


# ─── Risk Metrics ─────────────────────────────────────────────────────────────

async def save_risk_metrics(db: AsyncIOMotorDatabase, data: dict) -> dict:
    data["created_at"] = _now()
    result = await db.risk_metrics.insert_one(data)
    data["id"] = str(result.inserted_id)
    return data


async def get_latest_risk_metrics(db: AsyncIOMotorDatabase, portfolio_id: str) -> Optional[dict]:
    doc = await db.risk_metrics.find_one(
        {"portfolio_id": portfolio_id},
        sort=[("calculated_at", -1)],
    )
    return _serialize(doc) if doc else None


async def get_risk_history(db: AsyncIOMotorDatabase, portfolio_id: str, limit: int = 30) -> list[dict]:
    cursor = db.risk_metrics.find({"portfolio_id": portfolio_id}).sort("calculated_at", -1).limit(limit)
    return [_serialize(doc) async for doc in cursor]


# ─── Chat History ─────────────────────────────────────────────────────────────

async def save_chat_message(db: AsyncIOMotorDatabase, data: dict) -> dict:
    data["created_at"] = _now()
    result = await db.chat_history.insert_one(data)
    data["id"] = str(result.inserted_id)
    return data


async def get_chat_history(db: AsyncIOMotorDatabase, session_id: str, limit: int = 50) -> list[dict]:
    cursor = db.chat_history.find({"session_id": session_id}).sort("created_at", 1).limit(limit)
    return [_serialize(doc) async for doc in cursor]


async def get_user_sessions(db: AsyncIOMotorDatabase, user_id: str, limit: int = 20) -> list[Any]:
    pipeline = [
        {"$match": {"user_id": user_id}},
        {"$sort": {"created_at": -1}},
        {"$group": {
            "_id": "$session_id",
            "last_message": {"$first": "$content"},
            "last_active": {"$first": "$created_at"},
            "message_count": {"$sum": 1},
        }},
        {"$sort": {"last_active": -1}},
        {"$limit": limit},
    ]
    return [doc async for doc in db.chat_history.aggregate(pipeline)]