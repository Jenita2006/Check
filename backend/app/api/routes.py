from fastapi import APIRouter, Request

from app.core.config import settings
from app.schemas.health import HealthResponse
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.verify.service import VerificationService

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    models_loaded = getattr(request.app.state, "models_loaded", {})
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        offline_mode=settings.offline_mode,
        models_loaded=models_loaded,
        calibration_status="uncalibrated",
    )


@router.post("/verify", response_model=VerifyResponse, tags=["verification"])
def verify(payload: VerifyRequest, request: Request) -> VerifyResponse:
    service: VerificationService = request.app.state.verify_service
    return service.verify(payload)
