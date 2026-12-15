"""PDF text extraction and chunking utilities."""

from __future__ import annotations

import io
import re
from dataclasses import asdict, dataclass
from typing import Iterable

from pypdf import PdfReader


@dataclass(frozen=True)
class PageChunk:
    """A single indexed text chunk tied to a source PDF and 1-based page number."""

    text: str
    source: str
    page: int
    chunk_index: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PageChunk:
        return cls(
            text=data["text"],
            source=data["source"],
            page=int(data["page"]),
            chunk_index=int(data["chunk_index"]),
        )


def normalize_text(text: str) -> str:
    """Clean extracted PDF text while preserving paragraph breaks."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages_from_pdf(file_bytes: bytes, filename: str) -> tuple[list[tuple[int, str]], int]:
    """Extract (1-based page number, text) pairs and total page count from PDF bytes."""
    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)
    pages: list[tuple[int, str]] = []

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = normalize_text(raw_text)
        if cleaned:
            pages.append((idx, cleaned))

    return pages, total_pages


def chunk_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks along natural boundaries where possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, sentence, or word boundaries in the second half.
            search_from = start + chunk_size // 2
            split_at = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                pos = cleaned.rfind(sep, search_from, end)
                if pos != -1:
                    split_at = pos + len(sep)
                    break
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def process_pdfs(
    files: Iterable[tuple[str, bytes]],
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> tuple[list[PageChunk], dict[str, dict[str, int]]]:
    """Extract and chunk multiple PDFs.

    Returns:
        chunks: Flat list of PageChunk items.
        file_stats: Mapping of filename -> {"total_pages": int, "text_pages": int, "chunks": int}.
    """
    all_chunks: list[PageChunk] = []
    file_stats: dict[str, dict[str, int]] = {}

    for filename, file_bytes in files:
        pages, total_pages = extract_pages_from_pdf(file_bytes, filename)
        chunk_counter = 0

        for page_num, page_text in pages:
            for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                all_chunks.append(
                    PageChunk(
                        text=piece,
                        source=filename,
                        page=page_num,
                        chunk_index=chunk_counter,
                    )
                )
                chunk_counter += 1

        file_stats[filename] = {
            "total_pages": total_pages,
            "text_pages": len(pages),
            "chunks": chunk_counter,
        }

    return all_chunks, file_stats
