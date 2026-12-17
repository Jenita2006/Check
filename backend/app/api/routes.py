from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.core.config import settings
from app.schemas.ask import AskRequest, AskResponse
from app.schemas.health import HealthResponse
from app.schemas.reviews import (
    ReportRecord,
    ReviewDecisionRequest,
    ReviewItem,
    ReviewListResponse,
)
from app.schemas.sources import SourceListResponse, SourceUploadResponse
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.ingest.service import IngestionService
from app.services.qa.service import QAService
from app.services.report.distinctive import (
    build_evidence_passport,
    detect_source_conflicts,
    list_knowledge_gaps,
    run_stress_test,
)
from app.services.report.service import ReportReviewService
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
        calibration_status="calibrated" if registry.calibrator is not None else "uncalibrated",
    )


@router.post("/verify", response_model=VerifyResponse, tags=["verification"])
def verify(payload: VerifyRequest, request: Request) -> VerifyResponse:
    service: VerificationService = request.app.state.verify_service
    return service.verify(payload)


@router.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(payload: AskRequest, request: Request) -> AskResponse:
    qa_service: QAService = request.app.state.qa_service
    return qa_service.ask(payload)


@router.post("/ask/stream", tags=["qa"])
def ask_stream(payload: AskRequest, request: Request) -> StreamingResponse:
    qa_service: QAService = request.app.state.qa_service
    return StreamingResponse(qa_service.stream_ask(payload), media_type="text/event-stream")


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


@router.get("/reports/{report_id}", response_model=ReportRecord, tags=["reports"])
def get_report(report_id: str, request: Request) -> ReportRecord:
    service: ReportReviewService = request.app.state.report_service
    report = service.get_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@router.get("/reviews", response_model=ReviewListResponse, tags=["reviews"])
def list_reviews(
    request: Request,
    workspace_id: str | None = None,
    status: str | None = None,
) -> ReviewListResponse:
    service: ReportReviewService = request.app.state.report_service
    return ReviewListResponse(reviews=service.list_reviews(workspace_id=workspace_id, status=status))


@router.post("/reviews/{review_id}", response_model=ReviewItem, tags=["reviews"])
def submit_review(
    review_id: str,
    payload: ReviewDecisionRequest,
    request: Request,
) -> ReviewItem:
    service: ReportReviewService = request.app.state.report_service
    updated = service.submit_decision(review_id, payload)
    if updated is None:
        raise HTTPException(status_code=404, detail="Review item not found")
    return updated


@router.get("/reports/{report_id}/passport", tags=["distinctive"])
def get_evidence_passport(report_id: str, request: Request) -> dict:
    passport = build_evidence_passport(
        report_id=report_id,
        report_service=request.app.state.report_service,
        ingestion_service=request.app.state.ingestion_service,
        models_dir=settings.models_dir,
    )
    if passport is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return passport


@router.post("/stress-test", tags=["distinctive"])
def stress_test(payload: VerifyRequest, request: Request) -> dict:
    results = run_stress_test(
        response_text=payload.response_text,
        source_context=payload.source_context or [],
        verify_service=request.app.state.verify_service,
    )
    return {"results": results}


@router.get("/conflicts", tags=["distinctive"])
def source_conflicts(request: Request, workspace_id: str = "default") -> dict:
    conflicts = detect_source_conflicts(
        workspace_id=workspace_id,
        ingestion_service=request.app.state.ingestion_service,
    )
    return {"workspace_id": workspace_id, "conflicts": conflicts}


@router.post("/lms/gate", tags=["distinctive"])
def lms_gate(payload: VerifyRequest, request: Request) -> dict:
    verify_service: VerificationService = request.app.state.verify_service
    res = verify_service.verify(payload)
    released = res.recommendation == "ACCEPT"
    return {
        "released_to_learner": released,
        "routed_to": "learner" if released else "educator_review_queue",
        "verification": res.model_dump(),
    }


@router.get("/knowledge-gaps", tags=["distinctive"])
def knowledge_gaps(request: Request, workspace_id: str = "default") -> dict:
    gaps = list_knowledge_gaps(workspace_id=workspace_id, db_path=settings.db_path)
    return {"workspace_id": workspace_id, "knowledge_gaps": gaps}
