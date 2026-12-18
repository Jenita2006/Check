from pathlib import Path

import yaml

from app.main import app


def test_openapi_yaml_matches_live_app_schema() -> None:
    root = Path(__file__).resolve().parents[2]
    spec_path = root / "openapi.yaml"
    assert spec_path.exists(), "openapi.yaml is missing"
    on_disk = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    live = app.openapi()
    assert on_disk == live, "openapi.yaml is out of sync with live FastAPI schema"
