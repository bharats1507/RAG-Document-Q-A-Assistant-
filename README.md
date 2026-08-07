# 🧠 DocuMind — Document-Based Question Answering Assistant

A working Retrieval-Augmented Generation (RAG) app: upload documents, ask
questions, get answers grounded in the uploaded content — with the exact
source passages shown alongside every answer.

Built as a practical AI workflow, not a thin wrapper around an LLM API call:
the system retrieves relevant context from your documents **before**
generating a response, so answers are tied to what you uploaded instead of
a model's general training knowledge.

---

## ✨ Features

- 📤 Upload multiple `.pdf`, `.txt`, or `.md` files
- 🔍 Automatic text extraction (including multi-page PDFs)
- ✂️ Configurable chunking with overlap, to preserve context across boundaries
- 🧠 Embedding-based semantic search (sentence-transformers, with automatic
  TF-IDF fallback if no internet/model access is available)
- 🎯 Cosine-similarity retrieval, top-k configurable
- ⚡ Grounded answer generation via **Groq** (fast, low-latency inference on
  open-weight models), **or** a zero-API-key "extractive" mode that
  surfaces the most relevant sentences directly — the app is always fully
  functional, even with no API key
- 📖 Every answer is shown with the exact retrieved chunks and their
  relevance scores, so you can verify grounding yourself
- ⚠️ Handles empty queries, unsupported files, empty/corrupt/encrypted PDFs,
  and failed LLM calls without crashing
- 🎨 Clean, custom-styled interface (gradient header, status pills, answer
  cards) — not the default bare Streamlit look

---

## 🏗️ Architecture

```
Upload → Extract → Chunk → Embed → Index → Retrieve → Generate → Display
```

| Stage | File | What it does |
|---|---|---|
| Extraction | `rag/extraction.py` | Pulls raw text from PDF/TXT/MD, raises a clean `ExtractionError` for empty/corrupt/unsupported files |
| Chunking | `rag/chunking.py` | Splits text into overlapping word-based chunks |
| Embeddings | `rag/embeddings.py` | Converts chunks/queries to vectors (sentence-transformers, TF-IDF fallback) |
| Retrieval | `rag/retrieval.py` | In-memory vector store + cosine-similarity top-k search |
| Generation | `rag/generation.py` | Builds a grounded prompt from retrieved chunks, calls Groq, or falls back to extractive answering |
| UI | `app.py` | Streamlit interface tying the pipeline together |

This is a genuine retrieval-based workflow, not a single prompt-based
feature: the app never lets the LLM answer from memory. Retrieved chunks
are the *only* source of truth in the generation prompt, and the model is
explicitly instructed to say "not found in the uploaded documents" rather
than guessing.

### Design decisions

**Chunk size (default 180 words, ~40 word overlap).** Word count is used
instead of raw characters or a tokenizer, since it's intuitive to tune and
maps roughly to token count (~0.75 tokens/word for English) without adding
a tokenizer dependency. 180 words balances two failure modes: too small and
chunks lose surrounding context; too large and irrelevant text dilutes the
embedding and hurts retrieval precision. The ~22% overlap prevents answers
that straddle a chunk boundary from losing their supporting context.

**Embeddings with automatic fallback.** The primary path uses
`sentence-transformers` (`all-MiniLM-L6-v2`), a genuine dense embedding
model, not a keyword hack. If it can't load (no internet on first run to
fetch model weights, memory-constrained environment, etc.), the app
transparently falls back to TF-IDF vectors from scikit-learn, so the whole
pipeline still runs end-to-end. The active backend is shown in the UI so
this is never a silent behavior change.

**Retrieval via in-memory cosine similarity**, rather than a full vector
database (FAISS/Pinecone/Chroma). This keeps the project runnable with zero
external services for a portfolio/demo scale. The retrieval logic (embed
query → score every chunk → return top-k) is the same operation a real
vector DB performs — only the storage/indexing implementation would change
if you scaled this up, and that change is isolated to `retrieval.py`.

**Generation via Groq.** Groq hosts open-weight models (GPT-OSS, Llama,
Qwen) on custom inference hardware, which makes responses noticeably
faster than typical API latency — useful for a live demo. The default
model is `openai/gpt-oss-120b`; alternatives are selectable in the
sidebar.

**Reducing hallucination.** Three layers work together:
1. Retrieval narrows the LLM's input to only the top-k most relevant chunks.
2. The system prompt explicitly forbids answering from outside knowledge
   and requires an "I couldn't find this" response when context is
   insufficient.
3. Every answer is displayed next to its source chunks, so a user can
   independently verify the answer is actually supported by the text.

---

## 🚀 Getting started

```bash
git clone <your-repo-url>
cd doc-qa-assistant
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`).

### Using Groq-generated answers (optional)

By default, the app runs in **extractive mode** and needs no API key. To
get natural-language generated answers instead:

1. Get a free API key at [console.groq.com](https://console.groq.com).
2. Toggle "Use Groq for generated answers" in the sidebar.
3. Paste your API key into the sidebar field (kept only in-memory for the
   session — never written to disk or logged).

Or set a `GROQ_API_KEY` environment variable / `.env` file (see
`.env.example`) if you prefer not to paste keys into the UI each session.

---

## ☁️ Deploying on Render

This repo includes a `render.yaml` (Render's Infrastructure-as-Code file),
so Render can pick up the build/start commands automatically.

1. Push the repo to GitHub.
2. On [render.com](https://render.com) → **New +** → **Web Service** →
   connect your GitHub repo.
3. Render should detect `render.yaml` and pre-fill the settings. If it
   asks manually instead, set:
   - **Environment:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:**
     `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
     *(Render assigns the port dynamically via `$PORT` — you must bind to
     it and to `0.0.0.0`, not `localhost`, or the health check will fail.)*
4. Add `GROQ_API_KEY` under **Environment** in the Render dashboard if you
   want Groq-generated answers available by default (otherwise visitors
   can paste their own key in the sidebar).
5. Deploy. First boot can take a few minutes while dependencies install.

**A note on the free tier:** `sentence-transformers` pulls in PyTorch,
which is a large dependency (~1–2 GB) and needs more than the 512 MB RAM
on Render's free plan — the service may fail to build or crash on first
embedding call. Two ways to handle this:

- **Easiest:** delete/comment out `sentence-transformers` from
  `requirements.txt` before deploying to the free tier. The app will
  automatically use the TF-IDF fallback (see `rag/embeddings.py`) — it
  still runs the full pipeline end-to-end, just with a lighter-weight
  embedding method.
- **Better retrieval quality:** upgrade to a paid Render instance with
  more RAM and keep `sentence-transformers` in `requirements.txt`.

Render's free web services also spin down after inactivity and take
~30–60s to wake back up on the next request — expected on the free tier,
not a bug.

---

## 📁 Project structure

```
doc-qa-assistant/
├── app.py                  # Streamlit UI
├── rag/
│   ├── extraction.py        # PDF/TXT/MD text extraction
│   ├── chunking.py          # Overlapping chunk splitting
│   ├── embeddings.py        # sentence-transformers + TF-IDF fallback
│   ├── retrieval.py         # Vector store + cosine similarity search
│   └── generation.py        # Grounded Groq prompting + extractive fallback
├── sample_docs/
│   └── company_policy.txt   # Sample doc to try the app with immediately
├── .streamlit/
│   └── config.toml          # Theme configuration
├── requirements.txt
├── render.yaml               # Render deployment config
├── .env.example
└── README.md
```

## 🧪 Trying it immediately

A sample document is included at `sample_docs/company_policy.txt`. Upload
it, click **Process documents**, then try asking:

- "How many days' notice are needed to end the remote work arrangement?"
- "Who is eligible for remote work?"
- "What internet speed is required?"

## 🔭 Possible extensions

- Swap `retrieval.py`'s in-memory index for FAISS/Chroma/Pinecone for
  larger corpora
- Add OCR (e.g. `pytesseract`) for scanned/image-only PDFs
- Persist the index to disk so uploaded documents survive app restarts
- Add conversation memory for multi-turn follow-up questions
- Stream Groq responses token-by-token in the UI

## 📝 License

MIT — see `LICENSE`.
