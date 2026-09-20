import logging
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from app.config.settings import settings

logger = logging.getLogger(__name__)

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect_db():
    global _client, _db
    _client = AsyncIOMotorClient(settings.MONGODB_URI)
    _db = _client[settings.MONGODB_DB_NAME]

    # Create indexes on startup
    await _create_indexes()
    logger.info(f"✅ Connected to MongoDB: {settings.MONGODB_DB_NAME}")


async def disconnect_db():
    global _client
    if _client:
        _client.close()
        logger.info("🛑 MongoDB connection closed")


def get_db() -> AsyncIOMotorDatabase:
    if _db is None:
        raise RuntimeError("Database not initialized. Call connect_db() first.")
    return _db


async def _create_indexes():
    db = get_db()

    # Users
    await db.users.create_index("email", unique=True)
    await db.users.create_index("created_at")

    # Portfolios
    await db.portfolios.create_index("user_id")
    await db.portfolios.create_index([("user_id", 1), ("name", 1)], unique=True)
    await db.portfolios.create_index("updated_at")

    # Risk metrics (time-series)
    await db.risk_metrics.create_index([("portfolio_id", 1), ("calculated_at", -1)])

    # Chat history
    await db.chat_history.create_index("session_id")
    await db.chat_history.create_index("user_id")
    await db.chat_history.create_index("created_at")

    # Uploaded files
    await db.uploaded_files.create_index("user_id")
    await db.uploaded_files.create_index("uploaded_at")

    logger.info("✅ MongoDB indexes created")