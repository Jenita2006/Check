from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.core.config import settings
from app.schemas.health import HealthResponse
from app.schemas.sources import SourceListResponse, SourceUploadResponse
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.ingest.service import IngestionService
from app.services.retrieval.models import ModelRegistry
from app.services.verify.service import VerificationService

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    registry: ModelRegistry = request.app.state.model_registry
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        offline_mode=settings.offline_mode,
        models_loaded=registry.status(),
        calibration_status="uncalibrated",
    )


@router.post("/verify", response_model=VerifyResponse, tags=["verification"])
def verify(payload: VerifyRequest, request: Request) -> VerifyResponse:
    service: VerificationService = request.app.state.verify_service
    return service.verify(payload)


@router.post("/sources", response_model=SourceUploadResponse, tags=["sources"])
async def upload_source(
    request: Request,
    file: UploadFile = File(...),
    workspace_id: str = Form("default"),
    trust_tier: str = Form("standard"),
) -> SourceUploadResponse:
    ingestion: IngestionService = request.app.state.ingestion_service
    raw_bytes = await file.read()
    try:
        return ingestion.ingest_bytes(
            raw_bytes=raw_bytes,
            original_filename=file.filename or "upload.txt",
            workspace_id=workspace_id,
            trust_tier=trust_tier,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/sources", response_model=SourceListResponse, tags=["sources"])
def list_sources(request: Request, workspace_id: str = "default") -> SourceListResponse:
    ingestion: IngestionService = request.app.state.ingestion_service
    return SourceListResponse(
        workspace_id=workspace_id,
        sources=ingestion.list_sources(workspace_id=workspace_id),
    )


@router.delete("/sources/{source_id}", tags=["sources"])
def delete_source(source_id: str, request: Request, workspace_id: str = "default") -> dict[str, bool]:
    ingestion: IngestionService = request.app.state.ingestion_service
    deleted = ingestion.delete_source(source_id=source_id, workspace_id=workspace_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Source not found")
    return {"deleted": True}
