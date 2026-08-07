"""
generation.py
-------------
Turns (query + retrieved chunks) into a final answer that is grounded in
the retrieved context rather than the model's parametric memory.

Two modes:

1. LLM mode (Groq): the retrieved chunks are placed in the prompt as the
   ONLY allowed source of truth, with an explicit instruction to say
   "not found in the provided documents" rather than guessing. This is
   the "grounding" mechanism referenced in the brief -- the model never
   gets to answer from memory alone, and is told to say when the context
   doesn't cover the question. Groq is used here for its very low-latency
   inference on open-weight models (Llama / GPT-OSS / Qwen), which keeps
   the app feeling snappy for a live demo.

2. Extractive fallback mode (no API key configured): rather than silently
   doing nothing, the app returns the most relevant sentences from the
   top-ranked chunks directly, clearly labeled as "extractive mode". This
   means the whole pipeline (upload -> retrieve -> answer) is demoable and
   "working live" with zero paid API dependency, and still reduces
   hallucination risk to ~zero since nothing is generated, only extracted.
"""

from __future__ import annotations
from dataclasses import dataclass
import re

from .retrieval import RetrievedChunk

SYSTEM_PROMPT = """You are a document question-answering assistant.

Rules:
- Answer ONLY using the provided context chunks below.
- If the answer is not contained in the context, say clearly:
  "I couldn't find this in the uploaded documents."
- Do not use outside knowledge, even if you know the answer.
- Keep the answer concise and directly address the question.
- When useful, mention which source chunk(s) support your answer.
"""

# Groq's current recommended general-purpose model. Configurable from the
# sidebar; kept here as the default. See console.groq.com/docs/models for
# the full, up-to-date list if this ever gets deprecated.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


@dataclass
class GeneratedAnswer:
    answer: str
    mode: str  # "groq" or "extractive"


def _build_context_block(retrieved: list[RetrievedChunk]) -> str:
    parts = []
    for i, r in enumerate(retrieved, start=1):
        parts.append(
            f"[Chunk {i} | source: {r.chunk.source} | relevance: {r.score:.2f}]\n"
            f"{r.chunk.text}"
        )
    return "\n\n".join(parts)


def generate_answer(
    query: str,
    retrieved: list[RetrievedChunk],
    provider: str = "extractive",
    api_key: str | None = None,
    model: str = DEFAULT_GROQ_MODEL,
) -> GeneratedAnswer:
    if not retrieved:
        return GeneratedAnswer(
            answer="No relevant content was found in the uploaded documents "
            "for this question.",
            mode="none",
        )

    if provider == "groq" and api_key:
        try:
            context_block = _build_context_block(retrieved)
            return _generate_groq(query, context_block, api_key, model)
        except Exception as e:
            return GeneratedAnswer(
                answer=f"(LLM call failed, falling back to extractive mode: {e})\n\n"
                + _extractive_answer(query, retrieved),
                mode="extractive",
            )

    return GeneratedAnswer(answer=_extractive_answer(query, retrieved), mode="extractive")


def _generate_groq(
    query: str, context_block: str, api_key: str, model: str
) -> GeneratedAnswer:
    from groq import Groq

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        max_tokens=600,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {query}",
            },
        ],
    )
    text = completion.choices[0].message.content
    return GeneratedAnswer(answer=text.strip(), mode="groq")


def _extractive_answer(query: str, retrieved: list[RetrievedChunk]) -> str:
    """
    No-LLM fallback: pull the most relevant sentences out of the top chunks
    using simple keyword overlap, so the app is always fully functional.
    """
    query_terms = set(re.findall(r"\w+", query.lower()))
    query_terms = {t for t in query_terms if len(t) > 2}

    scored_sentences = []
    for r in retrieved:
        sentences = re.split(r"(?<=[.!?])\s+", r.chunk.text)
        for s in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            s_terms = set(re.findall(r"\w+", s_clean.lower()))
            overlap = len(query_terms & s_terms)
            if overlap > 0:
                scored_sentences.append((overlap, s_clean, r.chunk.source))

    scored_sentences.sort(key=lambda x: -x[0])
    top_sentences = scored_sentences[:4]

    if not top_sentences:
        best = retrieved[0]
        return (
            "No LLM API key configured, so this is extractive mode: "
            "showing the most relevant retrieved passage instead of a "
            f"generated answer.\n\n\"{best.chunk.text[:400]}...\"\n\n"
            f"(source: {best.chunk.source})"
        )

    lines = [
        "No Groq API key configured — extractive mode: most relevant "
        "sentences found in the documents:\n"
    ]
    for _, sentence, source in top_sentences:
        lines.append(f"• {sentence} (source: {source})")

    return "\n".join(lines)
