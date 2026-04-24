"""
Eduksha AI Backend — FastAPI Application
Lightweight version for Render free tier (< 512MB RAM).
No local ML models — all AI via HuggingFace remote API.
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
    logger.info("   Mode: Lightweight (remote API only, no local models)")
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
