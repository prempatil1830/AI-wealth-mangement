from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # App
    APP_NAME: str = "Wealth Management AI"
    DEBUG: bool = False
    API_VERSION: str = "v1"

    # MongoDB
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "wealth_management"

    def model_post_init(self, __context):
        # Fallback for old DATABASE_URL env var
        import os
        db_url = os.getenv("DATABASE_URL")
        if db_url and (self.MONGODB_URI == "mongodb://localhost:27017"):
            self.MONGODB_URI = db_url

    # LangChain
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: Optional[str] = None
    LLM_TEMPERATURE: float = 0.1

    # Groq
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # Market Data
    YFINANCE_CACHE_TTL: int = 300  # seconds

    # FAISS
    FAISS_INDEX_PATH: str = "data/vector_store/faiss_index"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # News
    NEWS_API_KEY: Optional[str] = None

    class Config:
        env_file = ".env"
        extra = "allow"


settings = Settings()