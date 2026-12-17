from typing import Literal
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    offline_mode: bool
    models_loaded: dict[str, bool]
    calibration_status: Literal["uncalibrated", "calibrated"]
