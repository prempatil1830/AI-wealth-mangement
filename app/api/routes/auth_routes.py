"""
auth_routes.py
--------------
JWT-based authentication routes for register and login.
Tokens are issued on successful auth and must be included
in all subsequent API requests as Bearer tokens.
"""

import logging
from fastapi import APIRouter, HTTPException, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase
from app.database.db import get_db
from app.database import crud
from app.models.user_model import UserCreate, UserLogin
from app.utils.auth import hash_password, verify_password
from app.utils.jwt_handler import create_access_token, get_current_user

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/register", status_code=201)
async def register(
    payload: UserCreate,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Register a new user, hash password, store in MongoDB, return JWT."""
    doc = await db.users.find_one({"user_id": payload.user_id})
    if doc:
        raise HTTPException(status_code=400, detail="User ID already exists.")

    hashed_pwd = hash_password(payload.password)
    user_data = {
        "user_id": payload.user_id,
        "email": payload.email,
        "hashed_password": hashed_pwd,
    }

    user = await crud.create_user(db, user_data)

    # Issue JWT token
    token = create_access_token({"sub": user["user_id"], "id": user.get("id", "")})

    return {
        "user_id": user["user_id"],
        "id": user.get("id", ""),
        "token": token,
        "message": "Account created successfully",
    }


@router.post("/login")
async def login(
    payload: UserLogin,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Authenticate user, verify password, return JWT."""
    doc = await db.users.find_one({"user_id": payload.user_id})
    if not doc:
        raise HTTPException(status_code=401, detail="Invalid User ID or password")

    if not verify_password(payload.password, doc.get("hashed_password", "")):
        raise HTTPException(status_code=401, detail="Invalid User ID or password")

    user = crud._serialize(doc)

    # Issue JWT token
    token = create_access_token({"sub": user["user_id"], "id": user.get("id", "")})

    return {
        "user_id": user["user_id"],
        "id": user.get("id", ""),
        "token": token,
        "message": "Login successful",
    }


@router.get("/me")
async def get_me(current_user: dict = Depends(get_current_user)):
    """Verify the current JWT token and return user info. Used for session validation."""
    return {"user_id": current_user["user_id"], "id": current_user["id"]}
