from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib


def load_calibrator(models_dir: Path) -> Optional[Any]:
    """Load calibrated logistic regression model if present on disk."""
    path = models_dir / "calibrator.joblib"
    if not path.exists():
        return None
    return joblib.load(path)
