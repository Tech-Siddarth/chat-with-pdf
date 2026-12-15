"""Unit tests for PDF processing, vector store, and RAG prompt formatting."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

from src.gemini_client import (
    PERSONALITY_MODES,
    GeminiRAG,
    build_context_block,
    build_rag_prompt,
    build_system_prompt,
)
from src.pdf_processor import PageChunk, chunk_text, process_pdfs
from src.vector_store import VectorStore


def _make_blank_pdf_bytes(num_pages: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_chunk_text_respects_size_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)
    # Adjacent chunks should share overlapping words.
    first_tail = chunks[0].split()[-1]
    assert first_tail in chunks[1]


def test_chunk_text_validation() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, chunk_overlap=100)


def test_process_pdfs_with_blank_pdf() -> None:
    pdf_bytes = _make_blank_pdf_bytes(num_pages=3)
    chunks, stats = process_pdfs([("empty.pdf", pdf_bytes)])
    assert chunks == []
    assert stats["empty.pdf"] == {"total_pages": 3, "text_pages": 0, "chunks": 0}


def test_process_pdfs_with_mocked_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.pdf_processor.extract_pages_from_pdf",
        lambda _bytes, _name: ([(1, "Alpha beta gamma."), (2, "Delta epsilon zeta.")], 2),
    )
    chunks, stats = process_pdfs([("sample.pdf", b"fake")], chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 2
    assert chunks[0].source == "sample.pdf"
    assert chunks[0].page == 1
    assert chunks[1].page == 2
    assert stats["sample.pdf"] == {"total_pages": 2, "text_pages": 2, "chunks": 2}


def test_vector_store_search_filter_remove_and_persistence(tmp_path: Path) -> None:
    store = VectorStore()
    c1 = PageChunk(text="Refunds are processed within 7 days.", source="policy.pdf", page=2, chunk_index=0)
    c2 = PageChunk(text="Quarterly revenue grew by 25%.", source="finance.pdf", page=5, chunk_index=0)
    c3 = PageChunk(text="Support hours are 9am to 5pm.", source="policy.pdf", page=4, chunk_index=1)

    store.add_chunks(
        [c1, c2, c3],
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.0, 0.7],
        ],
    )
    assert len(store) == 3

    results = store.search([0.95, 0.05, 0.0], top_k=2)
    assert results[0][0] == c1
    assert results[0][1] > results[1][1]

    filtered = store.search([1.0, 0.0, 0.0], top_k=2, source_filter=["finance.pdf"])
    assert len(filtered) == 1
    assert filtered[0][0] == c2

    save_dir = tmp_path / "store"
    store.save(save_dir)
    loaded = VectorStore.load(save_dir)
    assert len(loaded) == 3
    assert loaded.get_source_summary() == {
        "finance.pdf": {"chunks": 1, "pages_indexed": 1},
        "policy.pdf": {"chunks": 2, "pages_indexed": 2},
    }

    removed = loaded.remove_source("policy.pdf")
    assert removed == 2
    assert len(loaded) == 1


def test_rag_prompt_and_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = PageChunk(text="Project Apollo launched in 1969.", source="space.pdf", page=10, chunk_index=0)
    context = build_context_block([(chunk, 0.912)])
    assert "space.pdf" in context
    assert "Page: 10" in context

    prompt = build_rag_prompt("When did Apollo launch?", [(chunk, 0.912)])
    assert "Question: When did Apollo launch?" in prompt

    class FakeModels:
        def embed_content(self, **_kwargs):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])

        def generate_content(self, **_kwargs):
            return SimpleNamespace(text="It launched in 1969 [space.pdf, p. 10].")

    monkeypatch.setattr(
        "src.gemini_client.genai.Client",
        lambda api_key, vertexai=False: SimpleNamespace(models=FakeModels(), vertexai=vertexai),
    )

    rag = GeminiRAG(api_key="AIza-test-key")
    assert rag.client.vertexai is False
    vec = rag.embed_query("Apollo")
    assert vec == [0.1, 0.2, 0.3]
    answer = rag.generate_answer("When did Apollo launch?", [(chunk, 0.912)], personality="Dry & Sarcastic")
    assert "[space.pdf, p. 10]" in answer

    express_rag = GeminiRAG(api_key="AQ.test-express-key")
    assert express_rag.client.vertexai is True


def test_build_system_prompt_includes_personality() -> None:
    witty = build_system_prompt("Witty & Playful")
    assert PERSONALITY_MODES["Witty & Playful"] in witty
    assert "[filename, p. X]" in witty
    serious = build_system_prompt("Serious & Crisp")
    assert PERSONALITY_MODES["Serious & Crisp"] in serious
