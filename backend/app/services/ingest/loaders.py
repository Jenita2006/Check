import hashlib
import re
from pathlib import Path

import pandas as pd
from docx import Document
from pypdf import PdfReader

from app.core.thresholds import thresholds
from app.services.ingest.chunker import TextChunk, chunk_text_by_tokens

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv"}

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent path traversal and unsafe chars."""
    base = Path(filename).name.strip()
    if not base:
        return "document.txt"
    cleaned = _SAFE_NAME_RE.sub("_", base).lstrip(".")
    return cleaned or "document.txt"


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_and_chunk_file(
    file_path: Path,
    display_name: str,
    target_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[TextChunk]:
    """Load PDF, TXT, DOCX, or CSV and return token-chunked TextChunks with provenance."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    t_tokens = target_tokens or thresholds.retrieval.chunk_target_tokens
    o_tokens = overlap_tokens or thresholds.retrieval.chunk_overlap_tokens

    if ext == ".pdf":
        return _load_pdf(file_path, display_name, t_tokens, o_tokens)
    if ext == ".txt":
        return _load_txt(file_path, display_name, t_tokens, o_tokens)
    if ext == ".docx":
        return _load_docx(file_path, display_name, t_tokens, o_tokens)
    return _load_csv(file_path, display_name, t_tokens, o_tokens)


def _load_pdf(
    file_path: Path, display_name: str, target_tokens: int, overlap_tokens: int
) -> list[TextChunk]:
    reader = PdfReader(str(file_path))
    chunks: list[TextChunk] = []
    chunk_idx = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        page_chunks = chunk_text_by_tokens(
            text=text,
            source=display_name,
            file_type="PDF",
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            page=page_num,
            start_chunk_index=chunk_idx,
        )
        chunks.extend(page_chunks)
        chunk_idx += len(page_chunks)
    return chunks


def _load_txt(
    file_path: Path, display_name: str, target_tokens: int, overlap_tokens: int
) -> list[TextChunk]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return chunk_text_by_tokens(
        text=text,
        source=display_name,
        file_type="TXT",
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )


def _load_docx(
    file_path: Path, display_name: str, target_tokens: int, overlap_tokens: int
) -> list[TextChunk]:
    doc = Document(str(file_path))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)
    return chunk_text_by_tokens(
        text=text,
        source=display_name,
        file_type="DOCX",
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )


def _load_csv(
    file_path: Path, display_name: str, target_tokens: int, overlap_tokens: int
) -> list[TextChunk]:
    df = pd.read_csv(file_path)
    if df.empty:
        return []
    chunks: list[TextChunk] = []
    chunk_idx = 0
    for row_num, (_, row_series) in enumerate(df.iterrows(), start=1):
        row_text = "; ".join(f"{col}: {val}" for col, val in row_series.items())
        row_chunks = chunk_text_by_tokens(
            text=row_text,
            source=display_name,
            file_type="CSV",
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            row=row_num,
            start_chunk_index=chunk_idx,
        )
        chunks.extend(row_chunks)
        chunk_idx += len(row_chunks)
    return chunks
