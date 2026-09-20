from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.api.routes import chat_routes, portfolio_routes, risk_routes
from app.api.routes import rag_routes
from app.database.db import connect_db, disconnect_db
from app.config.logging_config import setup_logging
import logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    await connect_db()
    logger.info("✅ Wealth Management AI Backend started")
    yield
    await disconnect_db()
    logger.info("🛑 Backend shut down cleanly")


app = FastAPI(
    title="Wealth Management AI",
    description="Agentic AI-powered wealth management platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from app.api.routes import auth_routes
from app.api.routes import file_routes

app.include_router(chat_routes.router, prefix="/api/v1/chat", tags=["Chat"])
app.include_router(portfolio_routes.router, prefix="/api/v1/portfolio", tags=["Portfolio"])
app.include_router(risk_routes.router, prefix="/api/v1/risk", tags=["Risk"])
app.include_router(rag_routes.router, prefix="/api/v1/rag", tags=["RAG"])
app.include_router(auth_routes.router, prefix="/api/v1/auth", tags=["Auth"])
app.include_router(file_routes.router, prefix="/api/v1/files", tags=["Files"])


@app.get("/", include_in_schema=False)
async def root_redirect():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return None


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "service": "wealth-management-ai"}