import logging
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from motor.motor_asyncio import AsyncIOMotorDatabase
from app.database.db import get_db
from app.database import crud

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── Request / Response Schemas ───────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str        # "user" | "assistant"
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ChatRequest(BaseModel):
    user_id: str
    session_id: str | None = None
    message: str = Field(..., min_length=1, max_length=4000)
    portfolio_id: str | None = None   # Optional context


class ChatResponse(BaseModel):
    session_id: str
    message: str
    sources: list[str] = []
    agent_used: str = "planner"


class SessionListResponse(BaseModel):
    sessions: list[dict]


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.post("/message", response_model=ChatResponse)
async def send_message(
    req: ChatRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Send a message to the AI wealth management agent."""
    session_id = req.session_id or str(uuid.uuid4())

    # Fetch chat history for context
    history = await crud.get_chat_history(db, session_id)

    # Save user message
    await crud.save_chat_message(db, {
        "session_id": session_id,
        "user_id": req.user_id,
        "role": "user",
        "content": req.message,
    })

    # ── Planner Agent: classifies intent and routes to specialist agent ────────
    from app.agents.planner_agent import run_planner
    result = await run_planner(
        message=req.message,
        history=history,
        portfolio_id=req.portfolio_id,
        user_id=req.user_id,
        session_id=session_id,
    )
    reply = result["output"]
    sources: list[str] = result.get("sources", [])
    agent_used: str = result.get("agent_used", "planner_agent")
    # ──────────────────────────────────────────────────────────────────────────

    # Save assistant reply
    await crud.save_chat_message(db, {
        "session_id": session_id,
        "user_id": req.user_id,
        "role": "assistant",
        "content": reply,
    })

    return ChatResponse(
        session_id=session_id,
        message=reply,
        sources=sources,
        agent_used=agent_used,
    )


@router.get("/history/{session_id}", response_model=list[ChatMessage])
async def get_history(
    session_id: str,
    limit: int = 50,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Get conversation history for a session."""
    messages = await crud.get_chat_history(db, session_id, limit=limit)
    return messages


@router.get("/sessions/{user_id}", response_model=SessionListResponse)
async def get_sessions(
    user_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Get all chat sessions for a user."""
    sessions = await crud.get_user_sessions(db, user_id)
    return SessionListResponse(sessions=sessions)


@router.delete("/session/{session_id}")
async def delete_session(
    session_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Delete all messages in a session."""
    result = await db.chat_history.delete_many({"session_id": session_id})
    return {"deleted_count": result.deleted_count}