"""Google Gemini API wrapper for embeddings and grounded RAG chat."""

from __future__ import annotations

from typing import Iterator

from google import genai
from google.genai import types

from src.pdf_processor import PageChunk

AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
]
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIM = 768

PERSONALITY_MODES: dict[str, str] = {
    "Witty & Playful": (
        "Bring a warm, clever sense of humor—sprinkle in light wit, playful analogies, "
        "or a charming one-liner about dense documents while remaining super helpful and clear."
    ),
    "Dry & Sarcastic": (
        "Use sharp, deadpan wit and gentle sarcasm when summarizing dry prose or corporate jargon—"
        "entertaining and incisive, while always staying helpful and respectful to the user."
    ),
    "Serious & Crisp": (
        "Keep the tone strictly professional, direct, and concise with zero jokes."
    ),
}
DEFAULT_PERSONALITY = "Witty & Playful"

BASE_SYSTEM_PROMPT = """You are a precise, helpful document assistant.
Answer the user's question strictly using the provided PDF excerpts.

Rules:
1. Base every factual claim on the provided PDF excerpts—never invent facts, numbers, or citations.
2. Cite sources inline right after the claim using the format [filename, p. X], e.g. [report.pdf, p. 4].
3. If the excerpts do not contain enough information to answer the question, admit it clearly (with style matching your tone) rather than guessing or using outside knowledge.
4. Keep answers clear, well-structured, and accurate.

Tone & Personality:
{tone_instruction}
"""


def build_system_prompt(personality: str = DEFAULT_PERSONALITY) -> str:
    """Build the grounded system prompt with the chosen personality tone."""
    tone_instruction = PERSONALITY_MODES.get(
        personality, PERSONALITY_MODES[DEFAULT_PERSONALITY]
    )
    return BASE_SYSTEM_PROMPT.format(tone_instruction=tone_instruction)


def build_context_block(retrieved: list[tuple[PageChunk, float]]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    if not retrieved:
        return "No relevant excerpts were found in the indexed PDFs."

    sections: list[str] = []
    for idx, (chunk, score) in enumerate(retrieved, start=1):
        sections.append(
            f"--- Excerpt {idx} | File: {chunk.source} | Page: {chunk.page} | Score: {score:.3f} ---\n"
            f"{chunk.text}"
        )
    return "\n\n".join(sections)


def build_rag_prompt(question: str, retrieved: list[tuple[PageChunk, float]]) -> str:
    """Combine retrieved PDF excerpts and the user's question into one user turn."""
    context = build_context_block(retrieved)
    return (
        f"PDF Excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer strictly based on the excerpts above and include [filename, p. X] citations."
    )


def _format_history(
    chat_history: list[dict[str, str]],
    max_turns: int = 6,
) -> list[types.Content]:
    """Convert UI chat messages into Gemini Content turns."""
    recent = chat_history[-(max_turns * 2) :] if max_turns > 0 else []
    contents: list[types.Content] = []
    for msg in recent:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    return contents


class GeminiRAG:
    """Client wrapper for Gemini embeddings and grounded Q&A."""

    def __init__(
        self,
        api_key: str,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("A valid Gemini API key is required.")
        clean_key = api_key.strip()
        if clean_key.startswith("AQ."):
            self.client = genai.Client(vertexai=True, api_key=clean_key)
        else:
            self.client = genai.Client(api_key=clean_key)
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 50,
    ) -> list[list[float]]:
        """Generate normalized-ready embeddings in batches."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self.client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.embedding_dim,
                ),
            )
            for emb in response.embeddings:
                all_embeddings.append(list(emb.values))
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate a query embedding optimized for document retrieval."""
        vectors = self.embed_texts([query], task_type="RETRIEVAL_QUERY", batch_size=1)
        return vectors[0]

    def _build_contents(
        self,
        question: str,
        retrieved: list[tuple[PageChunk, float]],
        chat_history: list[dict[str, str]] | None = None,
    ) -> list[types.Content]:
        contents = _format_history(chat_history or [])
        prompt = build_rag_prompt(question, retrieved)
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))
        return contents

    def stream_answer(
        self,
        question: str,
        retrieved: list[tuple[PageChunk, float]],
        chat_history: list[dict[str, str]] | None = None,
        model: str = DEFAULT_CHAT_MODEL,
        temperature: float = 0.2,
        personality: str = DEFAULT_PERSONALITY,
    ) -> Iterator[str]:
        """Stream an answer grounded in retrieved PDF excerpts."""
        contents = self._build_contents(question, retrieved, chat_history)
        stream = self.client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(personality),
                temperature=temperature,
            ),
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text

    def generate_answer(
        self,
        question: str,
        retrieved: list[tuple[PageChunk, float]],
        chat_history: list[dict[str, str]] | None = None,
        model: str = DEFAULT_CHAT_MODEL,
        temperature: float = 0.2,
        personality: str = DEFAULT_PERSONALITY,
    ) -> str:
        """Generate a complete non-streaming answer grounded in retrieved PDF excerpts."""
        contents = self._build_contents(question, retrieved, chat_history)
        response = self.client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=build_system_prompt(personality),
                temperature=temperature,
            ),
        )
        return response.text or ""
