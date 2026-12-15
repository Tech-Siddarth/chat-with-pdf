"""Streamlit Chat-with-PDF application powered by Google Gemini."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.gemini_client import (
    AVAILABLE_MODELS,
    DEFAULT_CHAT_MODEL,
    DEFAULT_PERSONALITY,
    PERSONALITY_MODES,
    GeminiRAG,
)
from src.pdf_processor import process_pdfs
from src.vector_store import VectorStore

load_dotenv()

DATA_DIR = Path(__file__).parent / "data" / "vector_store"

st.set_page_config(
    page_title="Chat with PDF — Gemini AI",
    page_icon="📄",
    layout="wide",
)


def _init_state() -> None:
    if "store" not in st.session_state:
        try:
            st.session_state.store = VectorStore.load(DATA_DIR)
        except Exception:
            st.session_state.store = VectorStore()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _get_default_api_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY") or ""
    except Exception:
        return ""


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources & Excerpts ({len(sources)})", expanded=False):
        for idx, item in enumerate(sources, start=1):
            st.markdown(
                f"**{idx}. `{item['source']}` — Page {item['page']}** "
                f"(similarity: `{item['score']:.3f}`)"
            )
            st.caption(item["text"])
            if idx < len(sources):
                st.divider()


def _index_uploaded_files(
    uploaded_files: list,
    api_key: str,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    if not api_key.strip():
        st.error("Please enter your Gemini API key in the sidebar before indexing.")
        return

    file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]
    with st.status("Interrogating your PDFs (politely)...", expanded=True) as status:
        st.write("Slicing pages into bite-sized brain food...")
        chunks, stats = process_pdfs(
            file_payloads,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        empty_files = [name for name, info in stats.items() if info["chunks"] == 0]
        for name in empty_files:
            st.warning(
                f"`{name}` gave us the silent treatment—no extractable text found (it may be scanned/image-only)."
            )

        if not chunks:
            status.update(label="All pages came up blank—no text to index.", state="error")
            return

        store: VectorStore = st.session_state.store
        for filename in stats:
            store.remove_source(filename)

        st.write(f"Turning {len(chunks)} chunks into suspiciously accurate Gemini embeddings...")
        progress = st.progress(0.0)
        try:
            rag = GeminiRAG(api_key=api_key)
            batch_size = 50
            all_embeddings: list[list[float]] = []
            texts = [c.text for c in chunks]
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                all_embeddings.extend(
                    rag.embed_texts(batch, task_type="RETRIEVAL_DOCUMENT", batch_size=batch_size)
                )
                progress.progress(min((start + len(batch)) / len(texts), 1.0))
        except Exception as exc:
            status.update(label="Embedding failed.", state="error")
            st.error(f"Could not generate embeddings: {exc}")
            return

        store.add_chunks(chunks, all_embeddings)
        store.save(DATA_DIR)

        summary_parts = [
            f"`{name}` ({info['text_pages']}/{info['total_pages']} pages, {info['chunks']} chunks)"
            for name, info in stats.items()
            if info["chunks"] > 0
        ]
        st.write("Indexed: " + ", ".join(summary_parts))
        status.update(label="PDFs memorized! Ask away.", state="complete", expanded=False)


def _handle_question(
    question: str,
    api_key: str,
    model_name: str,
    personality: str,
    top_k: int,
    temperature: float,
    source_filter: list[str] | None,
) -> None:
    store: VectorStore = st.session_state.store
    if not api_key.strip():
        st.error("Even AI needs fuel—please add your Gemini API key in the sidebar.")
        return
    if len(store) == 0:
        st.warning("Nothing to read yet! Upload and index at least one PDF first.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            rag = GeminiRAG(api_key=api_key)
            with st.spinner("Rummaging through your PDFs with a magnifying glass..."):
                query_vec = rag.embed_query(question)
                retrieved = store.search(
                    query_vec,
                    top_k=top_k,
                    source_filter=source_filter or None,
                )

            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            answer_stream = rag.stream_answer(
                question=question,
                retrieved=retrieved,
                chat_history=history,
                model=model_name,
                temperature=temperature,
                personality=personality,
            )
            full_answer = st.write_stream(answer_stream)

            sources = [
                {
                    "source": chunk.source,
                    "page": chunk.page,
                    "score": score,
                    "text": chunk.text,
                }
                for chunk, score in retrieved
            ]
            _render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": full_answer, "sources": sources}
            )
        except Exception as exc:
            st.error(f"Gemini request failed: {exc}")


def main() -> None:
    _init_state()
    store: VectorStore = st.session_state.store

    with st.sidebar:
        st.title("📄 Chat with PDF")
        st.caption("Powered by Google Gemini, vector math & mild caffeine")

        api_key = st.text_input(
            "Gemini API Key",
            value=_get_default_api_key(),
            type="password",
            help="Get a free key from Google AI Studio (aistudio.google.com/apikey), or set GEMINI_API_KEY in .env / Streamlit Secrets.",
        )

        model_choice = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_MODELS + ["Custom..."],
            index=AVAILABLE_MODELS.index(DEFAULT_CHAT_MODEL),
        )
        if model_choice == "Custom...":
            model_name = st.text_input("Custom Model ID", value=DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL
        else:
            model_name = model_choice

        personality_options = list(PERSONALITY_MODES.keys())
        personality = st.selectbox(
            "Assistant Vibe",
            options=personality_options,
            index=personality_options.index(DEFAULT_PERSONALITY),
            help="Controls how witty or serious the answers sound (citations stay 100% factual).",
        )

        st.divider()
        st.subheader("Upload PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        with st.expander("RAG Settings", expanded=False):
            top_k = st.slider("Excerpts per question (Top-K)", min_value=2, max_value=12, value=5)
            chunk_size = st.slider("Chunk size (chars)", min_value=500, max_value=2500, value=1200, step=100)
            chunk_overlap = st.slider("Chunk overlap (chars)", min_value=0, max_value=500, value=200, step=50)
            temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

        if st.button(
            "Index Uploaded PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            _index_uploaded_files(
                uploaded_files=uploaded_files,
                api_key=api_key,
                chunk_size=chunk_size,
                chunk_overlap=min(chunk_overlap, chunk_size - 1),
            )

        st.divider()
        st.subheader("Indexed Knowledge Base")
        summary = store.get_source_summary()
        selected_sources: list[str] | None = None

        if not summary:
            st.info("No PDFs indexed yet.")
        else:
            all_sources = list(summary.keys())
            selected_sources = st.multiselect(
                "Filter search to specific PDFs",
                options=all_sources,
                default=all_sources,
            )
            for source, info in summary.items():
                col1, col2 = st.columns([0.82, 0.18])
                with col1:
                    st.markdown(
                        f"**{source}**  \n"
                        f"<small>{info['pages_indexed']} pages · {info['chunks']} chunks</small>",
                        unsafe_allow_html=True,
                    )
                with col2:
                    if st.button("🗑️", key=f"del_{source}", help=f"Remove {source}"):
                        store.remove_source(source)
                        store.save(DATA_DIR)
                        st.rerun()

            col_clear_chat, col_clear_kb = st.columns(2)
            with col_clear_chat:
                if st.button("Clear Chat", use_container_width=True):
                    st.session_state.messages = []
                    st.rerun()
            with col_clear_kb:
                if st.button("Clear PDFs", use_container_width=True):
                    store.clear()
                    store.save(DATA_DIR)
                    st.session_state.messages = []
                    st.rerun()

    st.header("Ask questions about your PDFs")
    summary = store.get_source_summary()
    if summary:
        st.caption(
            f"Ready · {len(summary)} PDF(s) · {len(store)} chunks · Model: `{model_name}` · Vibe: `{personality}`"
        )
    else:
        st.info(
            "👈 Drop your **Gemini API key** and some **PDFs** into the sidebar, "
            "hit **Index Uploaded PDFs**, and let me read the boring parts for you."
        )

    if summary and not st.session_state.messages:
        st.markdown("**Quick prompts:**")
        qcol1, qcol2, qcol3 = st.columns(3)
        if qcol1.button("Summarize with a little wit", use_container_width=True):
            st.session_state.pending_prompt = "Give me a crisp, entertaining summary of these PDFs with key citations."
        if qcol2.button("List key takeaways", use_container_width=True):
            st.session_state.pending_prompt = "What are the most important takeaways and facts in these documents?"
        if qcol3.button("Key terms & numbers", use_container_width=True):
            st.session_state.pending_prompt = "Extract the key terms, dates, and numbers mentioned in these PDFs."

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("sources", []))

    prompt = st.chat_input(
        "Ask anything about your indexed PDFs...",
        disabled=len(store) == 0,
    )
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        _handle_question(
            question=prompt,
            api_key=api_key,
            model_name=model_name,
            personality=personality,
            top_k=top_k,
            temperature=temperature,
            source_filter=selected_sources,
        )


if __name__ == "__main__":
    main()
