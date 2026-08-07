"""
retrieval.py
------------
A minimal in-memory vector store + cosine-similarity search.

For a portfolio/intermediate-level project this is intentionally simple
(numpy cosine similarity) rather than pulling in a full vector database
like FAISS/Pinecone/Chroma. That keeps the project runnable with zero
external services, while the retrieval *logic* (embed query -> score
every chunk -> return top-k) is identical to what a production vector DB
does under the hood. Swapping in FAISS/Chroma later would only touch this
file -- the rest of the pipeline (chunking, embeddings, generation)
doesn't need to change. See README for notes on scaling this up.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .chunking import Chunk


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class VectorIndex:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def build(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors

    def is_empty(self) -> bool:
        return self.vectors is None or len(self.chunks) == 0

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list[RetrievedChunk]:
        if self.is_empty():
            return []

        sims = _cosine_similarity(query_vector, self.vectors)
        top_k = min(top_k, len(self.chunks))
        top_idx = np.argsort(-sims)[:top_k]

        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(sims[i]))
            for i in top_idx
        ]


def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_vec = query_vec.reshape(1, -1)
    q_norm = np.linalg.norm(query_vec, axis=1, keepdims=True)
    m_norm = np.linalg.norm(matrix, axis=1, keepdims=True)

    q_norm[q_norm == 0] = 1e-8
    m_norm[m_norm == 0] = 1e-8

    q_unit = query_vec / q_norm
    m_unit = matrix / m_norm

    return (m_unit @ q_unit.T).flatten()
