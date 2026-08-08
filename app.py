"""
Document-Based Question Answering Assistant
--------------------------------------------
Streamlit app implementing a full retrieval-augmented workflow:

  upload -> extract -> chunk -> embed -> index -> retrieve -> generate

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import streamlit as st

from rag.extraction import extract_text, ExtractionError
from rag.chunking import chunk_text
from rag.embeddings import EmbeddingModel
from rag.retrieval import VectorIndex
from rag.generation import generate_answer, DEFAULT_GROQ_MODEL

st.set_page_config(
    page_title="DocuMind — Document Q&A Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Sora:wght@600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    #MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"] { visibility: hidden; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stExpandSidebarButton"] { visibility: visible !important; display: flex !important; }

    .block-container { padding-top: 1.5rem; max-width: 1150px; }

    .hero {
        background: linear-gradient(135deg, #6C5CE7 0%, #A29BFE 55%, #74B9FF 100%);
        border-radius: 20px;
        padding: 2.4rem 2.4rem 2rem 2.4rem;
        margin-bottom: 1.8rem;
        color: white;
        box-shadow: 0 12px 30px rgba(108, 92, 231, 0.25);
    }
    .hero h1 {
        font-family: 'Sora', sans-serif;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 .4rem 0;
        letter-spacing: -0.02em;
    }
    .hero p {
        font-size: 1.02rem;
        opacity: 0.94;
        margin: 0;
        max-width: 640px;
    }
    .hero-badges { margin-top: 1rem; }
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.35);
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        margin-right: 0.5rem;
        backdrop-filter: blur(6px);
    }

    .section-title {
        font-family: 'Sora', sans-serif;
        font-weight: 700;
        font-size: 1.15rem;
        margin: 0.4rem 0 0.9rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        color: #1F1B2E;
    }
    .step-chip {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px; height: 26px;
        border-radius: 50%;
        background: #6C5CE7;
        color: white;
        font-size: 0.8rem;
        font-weight: 700;
    }

    div[data-testid="stFileUploaderDropzone"] {
        border-radius: 14px;
        border: 1.5px dashed #B7ACF0;
        background: #F8F7FE;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: none;
        padding: 0.55rem 1.3rem;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6C5CE7, #8177EE);
        box-shadow: 0 4px 14px rgba(108, 92, 231, 0.35);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 18px rgba(108, 92, 231, 0.45);
        transform: translateY(-1px);
    }

    .status-pill {
        display: inline-block;
        background: #EDE9FE;
        color: #5B4BC4;
        padding: 0.45rem 0.9rem;
        border-radius: 10px;
        font-size: 0.88rem;
        font-weight: 500;
        border: 1px solid #DCD4FA;
    }

    .answer-card {
        border-radius: 16px;
        border: 1px solid #ECEAF8;
        background: white;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 18px rgba(31, 27, 46, 0.05);
    }
    .answer-question {
        font-weight: 700;
        font-size: 1.02rem;
        color: #1F1B2E;
        margin-bottom: 0.35rem;
    }
    .mode-badge-groq {
        display: inline-block;
        background: #E6FAF0;
        color: #0F9D58;
        border: 1px solid #BFF0D6;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .mode-badge-extractive {
        display: inline-block;
        background: #FFF6E5;
        color: #B7791F;
        border: 1px solid #F5DFA8;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .mode-badge-none {
        display: inline-block;
        background: #FDEBEB;
        color: #C0392B;
        border: 1px solid #F5C6C6;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }

    .footer-note {
        text-align: center;
        color: #9A94B5;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #EFEDF7;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "index" not in st.session_state:
    st.session_state.index = VectorIndex()
if "embedder" not in st.session_state:
    st.session_state.embedder = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------------------------------------------------
# Sidebar: settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    st.markdown("**Answer generation**")
    use_llm = st.toggle(
        "Use Groq for generated answers",
        value=False,
        help="Off = extractive mode (no key needed, pulls relevant sentences "
        "directly from your documents). On = natural-language answers "
        "generated by a Groq-hosted model, grounded in retrieved context.",
    )

    api_key, model_choice, provider_key = None, DEFAULT_GROQ_MODEL, "extractive"
    if use_llm:
        env_key = os.environ.get("GROQ_API_KEY", "")
        typed_key = st.text_input(
            "Groq API key",
            type="password",
            value="",
            placeholder=(
                "Server key configured — leave blank to use it"
                if env_key
                else "Paste your Groq API key"
            ),
            help="Get a free key at console.groq.com. Not stored anywhere — "
            "kept only in this session's memory. Leave blank to use the "
            "key configured on the server, if one is set.",
        )
        # A key typed here always overrides the server's key. The field
        # itself is never pre-filled, so the server's key is never
        # displayed or exposed to visitors.
        api_key = typed_key.strip() or env_key or None
        model_choice = st.selectbox(
            "Groq model",
            options=[
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.6-27b",
                "llama-3.3-70b-versatile",
            ],
            index=0,
        )
        provider_key = "groq"

    st.divider()
    st.markdown("**Chunking**")
    chunk_size = st.slider("Chunk size (words)", 50, 400, 180, step=10)
    overlap = st.slider("Chunk overlap (words)", 0, 150, 40, step=10)

    st.divider()
    st.markdown("**Retrieval**")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 4)

    st.divider()
    if st.button("🗑️ Clear all documents", use_container_width=True):
        st.session_state.index = VectorIndex()
        st.session_state.embedder = None
        st.session_state.processed_files = []
        st.session_state.history = []
        st.rerun()

# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🧠 DocuMind</h1>
        <p>Upload your documents and ask questions in plain English — every
        answer is grounded in your content and shown alongside its exact
        source passages, not the model's general knowledge.</p>
        <div class="hero-badges">
            <span class="hero-badge">📄 PDF · TXT · MD</span>
            <span class="hero-badge">🔎 Semantic Retrieval</span>
            <span class="hero-badge">⚡ Groq-Powered</span>
            <span class="hero-badge">🧩 Source-Grounded</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Step 1: Upload
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="section-title"><span class="step-chip">1</span> Upload documents</div>',
    unsafe_allow_html=True,
)
uploaded_files = st.file_uploader(
    "Upload one or more .pdf, .txt, or .md files",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

process_col, status_col = st.columns([1, 3])
with process_col:
    process_clicked = st.button("📥 Process documents", type="primary")

if process_clicked:
    if not uploaded_files:
        st.error("Please upload at least one file before processing.")
    else:
        all_chunks = []
        errors = []
        new_filenames = []

        with st.spinner("Extracting and chunking documents..."):
            for f in uploaded_files:
                try:
                    doc = extract_text(f.name, f.read())
                    chunks = chunk_text(
                        doc.text, source=doc.filename,
                        chunk_size=chunk_size, overlap=overlap,
                    )
                    if not chunks:
                        errors.append(f"'{f.name}' produced no chunks (empty content).")
                        continue
                    all_chunks.extend(chunks)
                    new_filenames.append(f.name)
                except ExtractionError as e:
                    errors.append(str(e))

        for e in errors:
            st.warning(f"⚠️ {e}")

        if all_chunks:
            with st.spinner("Generating embeddings and building the index..."):
                embedder = EmbeddingModel()
                texts = [c.text for c in all_chunks]
                embedder.fit_corpus(texts)
                vectors = embedder.embed(texts)

                st.session_state.embedder = embedder
                st.session_state.index.build(all_chunks, vectors)
                st.session_state.processed_files = new_filenames

            st.success(
                f"✅ Indexed {len(all_chunks)} chunks from "
                f"{len(new_filenames)} document(s) using "
                f"**{embedder.backend}** embeddings."
            )
        elif not errors:
            st.error("No usable text was extracted from the uploaded file(s).")

if st.session_state.processed_files:
    st.markdown(
        f'<span class="status-pill">📚 Indexed: '
        f'{", ".join(st.session_state.processed_files)} • '
        f'{len(st.session_state.index.chunks)} chunks • '
        f'embeddings: {st.session_state.embedder.backend}</span>',
        unsafe_allow_html=True,
    )

st.write("")
st.markdown(
    '<div class="section-title"><span class="step-chip">2</span> Ask a question</div>',
    unsafe_allow_html=True,
)

question = st.text_input(
    "Your question",
    placeholder="e.g. What are the eligibility requirements described in the document?",
    label_visibility="collapsed",
)
ask_clicked = st.button("🔎 Get answer", type="primary")

if ask_clicked:
    if st.session_state.index.is_empty():
        st.error("Please upload and process at least one document first.")
    elif not question.strip():
        st.error("Please enter a question.")
    else:
        with st.spinner("Retrieving relevant context..."):
            query_vec = st.session_state.embedder.embed([question])[0]
            retrieved = st.session_state.index.search(query_vec, top_k=top_k)

        with st.spinner("Generating grounded answer..."):
            result = generate_answer(
                question, retrieved,
                provider=provider_key, api_key=api_key, model=model_choice,
            )

        st.session_state.history.insert(0, (question, result, retrieved))

# ---------------------------------------------------------------------------
# Step 3: Answer + source context (most recent first)
# ---------------------------------------------------------------------------
if st.session_state.history:
    st.write("")
    st.markdown(
        '<div class="section-title"><span class="step-chip">3</span> Answers</div>',
        unsafe_allow_html=True,
    )

    badge_class = {
        "groq": "mode-badge-groq",
        "extractive": "mode-badge-extractive",
        "none": "mode-badge-none",
    }
    badge_label = {
        "groq": "⚡ Groq — grounded generation",
        "extractive": "📎 Extractive mode (no LLM key)",
        "none": "⚠️ No context found",
    }

    for question, result, retrieved in st.session_state.history:
        cls = badge_class.get(result.mode, "mode-badge-extractive")
        label = badge_label.get(result.mode, result.mode)

        st.markdown(
            f"""
            <div class="answer-card">
                <div class="answer-question">Q: {question}</div>
                <span class="{cls}">{label}</span>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(result.answer)
        st.markdown("</div>", unsafe_allow_html=True)

        if retrieved:
            with st.expander(f"📖 View {len(retrieved)} retrieved source chunk(s)"):
                for i, r in enumerate(retrieved, start=1):
                    st.markdown(
                        f"**Chunk {i}** — `{r.chunk.source}` "
                        f"(relevance: {r.score:.3f})"
                    )
                    st.text(r.chunk.text)
                    st.markdown("---")

st.markdown(
    '<div class="footer-note">DocuMind · Retrieval-Augmented Document Q&A</div>',
    unsafe_allow_html=True,
)
