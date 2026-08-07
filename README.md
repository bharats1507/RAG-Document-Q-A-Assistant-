# DocuMind — Document-Based Question Answering Assistant-

I built DocuMind to solve a simple problem: I wanted to upload a document and
actually ask it questions, instead of scrolling through pages looking for one
paragraph. This is a Retrieval-Augmented Generation (RAG) app — you upload
one or more documents, ask a question in plain English, and get back an
answer that's grounded in what you uploaded, with the exact source passages
shown alongside it so you can verify it yourself.

It's not a thin wrapper around a chatbot API. The system retrieves the
relevant parts of your documents first, and only then generates an answer
from that retrieved context — so answers stay tied to your content instead
of drifting into whatever the model happens to already know.

---

## What it does

- Upload multiple `.pdf`, `.txt`, or `.md` files at once
- Extracts text automatically, including multi-page PDFs
- Splits long documents into overlapping chunks so context isn't lost at
  chunk boundaries
- Converts chunks into embeddings and searches them by semantic similarity,
  not just keyword matching
- Retrieves the top-k most relevant chunks for a given question
- Generates a grounded answer using Groq, or falls back to an "extractive"
  mode (no API key needed) that pulls the most relevant sentences directly
  out of your documents
- Shows every answer next to its supporting source chunks and relevance
  scores, so nothing is a black box
- Handles the messy cases gracefully — empty uploads, unsupported file
  types, corrupt or password-protected PDFs, empty questions, failed API
  calls — instead of crashing
- Custom-styled interface instead of the default bare Streamlit look

---

## How it works

```
Upload → Extract → Chunk → Embed → Index → Retrieve → Generate → Display
```

| Stage | File | What happens |
|---|---|---|
| Extraction | `rag/extraction.py` | Pulls raw text out of PDF/TXT/MD files |
| Chunking | `rag/chunking.py` | Splits text into overlapping word-based chunks |
| Embeddings | `rag/embeddings.py` | Turns chunks and questions into vectors |
| Retrieval | `rag/retrieval.py` | In-memory vector store, cosine-similarity search |
| Generation | `rag/generation.py` | Builds a grounded prompt from retrieved chunks and calls Groq, or falls back to extractive answering |
| UI | `app.py` | Streamlit interface tying it all together |

I made a few decisions worth explaining:

**Chunk size.** I default to 180-word chunks with 40 words of overlap.
Too small and a chunk loses the surrounding context it needs; too large and
irrelevant text dilutes the embedding, which hurts retrieval accuracy. The
overlap means an answer that straddles a chunk boundary doesn't lose its
supporting context. Both are adjustable from the sidebar.

**Embeddings with a fallback.** I use `sentence-transformers` for real
semantic embeddings by default. If that can't load — no internet on first
run, a constrained environment, whatever — the app automatically falls back
to TF-IDF vectors instead of breaking. Whichever one is active gets shown
in the UI, so it's never a silent switch.

**Keeping retrieval simple.** I use an in-memory cosine-similarity search
rather than pulling in a full vector database. It's the same core operation
a vector DB does — embed the query, score every chunk, return the top
matches — just without the extra infrastructure. If I ever need to scale
this to a much larger document set, that logic lives entirely in
`retrieval.py` and can be swapped out without touching the rest of the
pipeline.

**Why Groq for generation.** Groq runs open-weight models (GPT-OSS, Llama,
Qwen) on custom inference hardware, so responses come back noticeably
faster than typical API latency. That matters for something meant to feel
responsive. The default model is `openai/gpt-oss-120b`, with a few
alternatives selectable in the sidebar.

**Keeping answers honest.** Three things work together to stop the model
from making things up: retrieval only ever hands it the top-k relevant
chunks, the system prompt explicitly tells it to say "I couldn't find this"
rather than guess, and every answer is shown next to the exact source text
it came from so you can check it yourself.

---

## Running it locally

```bash
git clone <your-repo-url>
cd doc-qa-assistant
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints, usually `http://localhost:8501`.

### Turning on Groq-generated answers

By default the app runs in extractive mode and needs no key at all. To get
natural-language generated answers instead:

1. Get a free key at [console.groq.com](https://console.groq.com).
2. Toggle "Use Groq for generated answers" in the sidebar.
3. Paste the key into the sidebar field — it stays in memory for the
   session only, never written to disk or logged anywhere.

You can also set a `GROQ_API_KEY` environment variable or copy
`.env.example` to `.env` if you'd rather not paste the key in each time.

---

## Deploying on Render

A `render.yaml` is included, so Render can pick up the build and start
commands on its own.

1. Push this repo to GitHub.
2. On [render.com](https://render.com) → **New +** → **Web Service** →
   connect the repo.
3. Render should detect `render.yaml` automatically. If it asks for
   settings manually instead, use:
   - **Environment:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:**
     `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
4. Add `GROQ_API_KEY` under **Environment** in the Render dashboard if you
   want generated answers on by default for anyone visiting the deployed
   app.
5. Deploy. The first build takes a few minutes while dependencies install.

**One thing to know about the free tier:** `sentence-transformers` pulls in
PyTorch, which needs more RAM than Render's free 512 MB plan offers, so the
build can fail or crash on the first embedding call. Two options:

- Remove `sentence-transformers` from `requirements.txt` before deploying
  on the free tier — the app automatically switches to TF-IDF embeddings
  and still works end to end.
- Or move to a paid Render plan with more RAM and keep
  `sentence-transformers` for better retrieval quality.

Render's free tier also spins the service down after inactivity, so the
first request after a while takes 30–60 seconds to wake back up — that's
normal, not a bug.

---

## Project structure

```
doc-qa-assistant/
├── app.py                   # Streamlit UI
├── rag/
│   ├── extraction.py        # PDF/TXT/MD text extraction
│   ├── chunking.py          # Overlapping chunk splitting
│   ├── embeddings.py        # sentence-transformers + TF-IDF fallback
│   ├── retrieval.py         # Vector store + cosine similarity search
│   └── generation.py        # Grounded Groq prompting + extractive fallback
├── sample_docs/
│   └── company_policy.txt   # A sample document to try the app with right away
├── .streamlit/
│   └── config.toml          # Theme configuration
├── requirements.txt
├── render.yaml               # Render deployment config
├── .env.example
└── README.md
```

## Try it right away

There's a sample document at `sample_docs/company_policy.txt`. Upload it,
click **Process documents**, then ask something like:

- "How many days' notice are needed to end the remote work arrangement?"
- "Who is eligible for remote work?"
- "What internet speed is required?"

## What I'd add next

- Swap the in-memory index for FAISS/Chroma/Pinecone to handle much larger
  document sets
- Add OCR support for scanned/image-only PDFs
- Persist the index to disk so uploaded documents survive a restart
- Add conversation memory for multi-turn follow-up questions
- Stream Groq responses token-by-token instead of waiting for the full reply

## License

MIT — see `LICENSE`.
