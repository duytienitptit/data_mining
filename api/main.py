"""
Diabetes Prediction API — Main Application

FastAPI server serving ML models for diabetes risk prediction.
Built by Tiến as part of the Data Mining team project.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.core.config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION,
    CORS_ORIGINS,
)
from api.services.model_service import model_service
from api.services.cluster_service import cluster_service
from api.routers import predict, cluster, health

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup: load models
    logger.info("=" * 60)
    logger.info("🚀 Starting Diabetes Prediction API")
    logger.info("=" * 60)

    pred_loaded = model_service.load()
    if pred_loaded:
        logger.info(f"✅ Prediction model loaded: {model_service.model_type}")
    else:
        logger.warning("⚠️  Prediction model not found — run train_temp_model.py first")

    cluster_loaded = cluster_service.load()
    if cluster_loaded:
        logger.info(f"✅ Clustering model loaded: {cluster_service.model_type}")
    else:
        logger.warning(
            "⚠️  Clustering model not found — using probability-based fallback"
        )

    logger.info("=" * 60)
    logger.info(f"📖 Swagger UI: http://localhost:8000/docs")
    logger.info(f"📋 ReDoc:      http://localhost:8000/redoc")
    logger.info("=" * 60)

    yield

    # Shutdown
    logger.info("👋 Shutting down Diabetes Prediction API")


# Create FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict.router)
app.include_router(cluster.router)
app.include_router(health.router)


@app.get("/", tags=["Root"])
async def root():
    """API root — redirect to docs."""
    return {
        "message": "🏥 Diabetes Prediction API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/api/v1/health",
    }
