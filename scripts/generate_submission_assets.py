#!/usr/bin/env python3
"""Generate openapi.yaml from FastAPI and render docs/architecture.png."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.main import app


def export_openapi() -> Path:
    spec = app.openapi()
    out = ROOT / "openapi.yaml"
    out.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return out


def render_architecture_png() -> Path:
    from PIL import Image, ImageDraw

    w, h = 1280, 620
    img = Image.new("RGB", (w, h), "#f8fafc")
    draw = ImageDraw.Draw(img)

    draw.text((40, 24), "SatyaCheck — Offline Verification & Local Q&A Architecture", fill="#0f172a")

    boxes = [
        (40, 80, 280, 180, "#dbeafe", "#1d4ed8", "1. Inputs & Sources\nPDF / TXT / DOCX / CSV\nSQLite + Workspace Isolation"),
        (330, 80, 590, 180, "#e0e7ff", "#4338ca", "2. Hybrid Retrieval\nFAISS (bge-small-en-v1.5)\n+ BM25 + MiniLM Reranker"),
        (640, 80, 920, 180, "#fef3c7", "#b45309", "3. P7 Q&A Layer\nQwen3.5-4B / Extractive\n+ sqlglot Read-Only SQL"),
        (970, 80, 1240, 180, "#dcfce7", "#15803d", "4. P2 /verify API\nExternal AI / LMS Responses\n+ Optional source_context"),
        (160, 250, 1120, 390, "#fee2e2", "#b91c1c", "5. Shared Verification Engine (100% Offline CPU)\nClaims Splitter -> NLI (DeBERTa-v3) + Span Detector (ModernBERT) + Number/Date/Negation Rules\n+ Self-Contradiction + Offline Citation Check + Template Explanations"),
        (160, 450, 610, 560, "#f1f5f9", "#334155", "6. Reliability Scoring & Calibration\nLogistic Regression + Contradiction Cap\nVerdict + ACCEPT / HUMAN_REVIEW / REJECT"),
        (670, 450, 1120, 560, "#ede9fe", "#6d28d9", "7. Dashboard & Governance\nEvidence Split-View | Review Queue\nEvidence Passport | LMS Gate | Stress Test"),
    ]

    for x1, y1, x2, y2, fill, outline, label in boxes:
        draw.rounded_rectangle([x1, y1, x2, y2], radius=12, fill=fill, outline=outline, width=3)
        draw.multiline_text((x1 + 14, y1 + 18), label, fill="#0f172a", spacing=6)

    # Arrows
    draw.line([(280, 130), (330, 130)], fill="#475569", width=3)
    draw.line([(590, 130), (640, 130)], fill="#475569", width=3)
    draw.line([(780, 180), (780, 250)], fill="#475569", width=3)
    draw.line([(1105, 180), (1050, 250)], fill="#475569", width=3)
    draw.line([(460, 250), (460, 180)], fill="#475569", width=3)
    draw.line([(500, 390), (400, 450)], fill="#475569", width=3)
    draw.line([(780, 390), (880, 450)], fill="#475569", width=3)

    out = ROOT / "docs" / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


if __name__ == "__main__":
    print("Exported:", export_openapi())
    print("Rendered:", render_architecture_png())
