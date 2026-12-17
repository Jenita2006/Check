import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TextChunk:
    text: str
    source: str
    file_type: str
    chunk_index: int
    char_start: int
    char_end: int
    page: Optional[int] = None
    row: Optional[int] = None


_TOKEN_RE = re.compile(r"\S+")


def chunk_text_by_tokens(
    text: str,
    source: str,
    file_type: str,
    target_tokens: int = 200,
    overlap_tokens: int = 40,
    page: Optional[int] = None,
    row: Optional[int] = None,
    start_chunk_index: int = 0,
) -> list[TextChunk]:
    """Split text into overlapping token windows (~200 tokens, overlap 40),
    preserving exact character offsets within the unit (page, row, or file).
    """
    if not text or not text.strip():
        return []

    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be smaller than target_tokens")

    matches = list(_TOKEN_RE.finditer(text))
    if not matches:
        return []

    step = target_tokens - overlap_tokens
    chunks: list[TextChunk] = []
    idx = 0
    chunk_num = start_chunk_index

    while idx < len(matches):
        end_idx = min(idx + target_tokens, len(matches))
        char_start = matches[idx].start()
        char_end = matches[end_idx - 1].end()
        chunk_str = text[char_start:char_end].strip()
        if chunk_str:
            chunks.append(
                TextChunk(
                    text=chunk_str,
                    source=source,
                    file_type=file_type,
                    chunk_index=chunk_num,
                    char_start=char_start,
                    char_end=char_end,
                    page=page,
                    row=row,
                )
            )
            chunk_num += 1
        if end_idx >= len(matches):
            break
        idx += step

    return chunks
