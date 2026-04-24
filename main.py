"""
Eduksha AI Backend — FastAPI Application
Production-ready with CORS, logging, retry, and fallback resilience.
"""
import os
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load env before anything else
load_dotenv()

from app.routes.ai_routes import router as ai_router

# ─── Logging ───
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eduksha")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("🚀 Eduksha AI Backend starting...")
    logger.info(f"   HF Model: {os.getenv('HF_MODEL', 'not set')}")
    logger.info(f"   Port: {os.getenv('PORT', '8000')}")

    # Pre-warm connections — but don't block startup
    try:
        from app.services.rag_service import _get_embedder
        logger.info("   Loading embedding model...")
        _get_embedder()
        logger.info("   ✅ Embedding model loaded")
    except Exception as e:
        logger.warning(f"   ⚠️ Embedding model not loaded (will use fallback): {e}")

    yield
    logger.info("Eduksha AI Backend shutting down")


# ─── App ───
app = FastAPI(
    title="Eduksha AI API",
    description="AI-powered study assistant backend with resilient fallback architecture",
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS ───
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routes ───
app.include_router(ai_router)


@app.get("/")
async def root():
    return {
        "service": "Eduksha AI API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": [
            "/api/v1/summarize",
            "/api/v1/chat",
            "/api/v1/generate-test",
            "/api/v1/generate-flashcards",
            "/api/v1/generate-audio-text",
            "/api/v1/process-file",
            "/api/v1/health",
        ],
    }
