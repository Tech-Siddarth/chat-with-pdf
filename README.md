# Chat with PDF (Google Gemini + Streamlit)

A ready-to-use **Chat with PDF** AI application that lets you upload one or multiple PDFs, index them using Gemini embeddings + a persistent NumPy vector store, and chat with grounded answers and `[filename, p. X]` citations.

## Features
- **Multi-PDF upload & indexing**: Extract page-aware chunks from one or many PDFs at once.
- **Google Gemini RAG**: Uses `gemini-embedding-001` for semantic retrieval and Gemini chat models (`gemini-3.5-flash-lite`, `gemini-3-flash-preview`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`) for streaming responses.
- **Page citations & source inspector**: Every answer cites `[filename, p. X]` and includes an expandable **Sources & Excerpts** view with similarity scores.
- **Document filtering & persistence**: Indexed vectors are saved in `data/vector_store/` across restarts, and you can filter questions to specific PDFs or remove individual files.

## Quick Start

1. **Navigate to the project folder**
   ```powershell
   cd C:\Users\kumar\.gemini\antigravity\scratch\chat-with-pdf
   ```

2. **Configure your Gemini API key**
   Copy `.env.example` to `.env` and add your key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```powershell
   Copy-Item .env.example .env
   ```
   *(Or paste your API key directly in the app sidebar when it opens.)*

3. **Run the app**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

## Project Structure

```text
chat-with-pdf/
├── app.py                  # Streamlit UI & chat workflow
├── src/
│   ├── pdf_processor.py    # PDF text extraction & smart overlapping chunker
│   ├── vector_store.py     # NumPy cosine-similarity store with disk persistence
│   └── gemini_client.py    # Google GenAI SDK wrapper (embeddings + streaming Q&A)
├── tests/
│   └── test_app.py         # Unit tests
├── requirements.txt
└── .env.example
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Free Deployment

### Option 1: Streamlit Community Cloud (Easiest, $0)
1. Push this `chat-with-pdf` folder to a GitHub repository (`.gitignore` excludes `.env`, `.venv/`, and `data/`).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`, then click **Deploy**.
4. *(Optional)* To pre-configure a shared key, open **App settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
   *(If you skip Secrets, each visitor can enter their own free Gemini API key in the sidebar.)*

### Option 2: Hugging Face Spaces (Free)
Create a new Space with the **Streamlit** SDK (or Docker), upload the repo files, and set `GEMINI_API_KEY` under **Settings → Variables and secrets**.

