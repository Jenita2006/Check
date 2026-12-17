import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import settings
from app.core.db import init_db
from app.core.logging import configure_logging, get_logger
from app.services.ingest.service import IngestionService
from app.services.qa.generator import build_generator
from app.services.qa.service import QAService
from app.services.report.service import ReportReviewService
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.models import ModelRegistry
from app.services.verify.service import VerificationService

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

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

    registry = ModelRegistry(models_dir=settings.models_dir)
    models_loaded = registry.load_startup_models()
    ingestion_service = IngestionService(data_dir=settings.data_dir, db_path=settings.db_path)
    verify_service = VerificationService(
        registry=registry,
        ingestion_service=ingestion_service,
        db_path=settings.db_path,
    )
    generator, llm_loaded = build_generator(settings.models_dir, settings.llm_filename)
    registry.generator = generator if llm_loaded else None
    models_loaded["generator"] = llm_loaded
    qa_service = QAService(
        ingestion_service=ingestion_service,
        retriever=HybridRetriever(registry),
        generator=generator,
        verify_service=verify_service,
        db_path=settings.db_path,
    )

    app.state.model_registry = registry
    app.state.ingestion_service = ingestion_service
    app.state.verify_service = verify_service
    app.state.qa_service = qa_service
    app.state.report_service = ReportReviewService(db_path=settings.db_path)

    logger.info(
        "satyacheck_started",
        version=settings.app_version,
        offline_mode=settings.offline_mode,
        models_loaded=models_loaded,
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

    frontend_dist = settings.base_dir / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()
