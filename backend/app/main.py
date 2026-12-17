import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.core.db import init_db
from app.core.logging import configure_logging, get_logger
from app.services.verify.service import VerificationService

if settings.offline_mode:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    init_db(settings.db_path)

    app.state.models_loaded = {
        "embeddings": False,
        "reranker": False,
        "nli": False,
        "span_detector": False,
        "generator": False,
    }
    app.state.verify_service = VerificationService(db_path=settings.db_path)
    logger.info(
        "satyacheck_started",
        version=settings.app_version,
        offline_mode=settings.offline_mode,
    )
    yield
    logger.info("satyacheck_stopped")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Offline AI Hallucination Detection & Local Q&A Platform",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix=settings.api_prefix)
    return app


app = create_app()
