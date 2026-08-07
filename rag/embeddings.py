"""
embeddings.py
-------------
Turns text chunks and queries into vectors for similarity search.

Primary path: sentence-transformers ("all-MiniLM-L6-v2"), a small, fast,
well-regarded open-source embedding model (384 dimensions). This is a real
dense-embedding model, not a bag-of-words hack, and runs locally / free of
charge with no API key.

Fallback path: if sentence-transformers or its model weights aren't
available (no internet on first run, low-memory environment, etc.), the
pipeline automatically falls back to TF-IDF vectors. This keeps the app
"working live" even in constrained environments, and is intentionally
transparent to the user (the UI shows which mode is active) rather than
silently failing -- see "basic handling for invalid files or empty
queries" and general robustness requirements in the brief.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class EmbeddingResult:
    vectors: np.ndarray  # shape (n_texts, dim)
    backend: str  # "sentence-transformers" or "tfidf"


class EmbeddingModel:
    """
    Lazily loads the best available embedding backend and exposes a single
    .embed(texts) -> np.ndarray interface regardless of which backend is used.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.backend = None
        self._st_model = None
        self._tfidf = None
        self._tfidf_fitted = False
        self._init_backend()

    def _init_backend(self):
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name)
            self.backend = "sentence-transformers"
        except Exception:
            # Any failure (not installed, no internet to fetch weights,
            # unsupported platform, etc.) -> fall back gracefully.
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(stop_words="english")
            self.backend = "tfidf"

    def fit_corpus(self, texts: list[str]):
        """
        TF-IDF needs to see the full corpus vocabulary before transforming.
        No-op for sentence-transformers (which needs no fitting).
        Must be called once before embed() when backend == 'tfidf'.
        """
        if self.backend == "tfidf" and texts:
            self._tfidf.fit(texts)
            self._tfidf_fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1))

        if self.backend == "sentence-transformers":
            vecs = self._st_model.encode(
                texts, show_progress_bar=False, convert_to_numpy=True
            )
            return vecs

        # tfidf fallback
        if not self._tfidf_fitted:
            # Query-time call before fit_corpus was ever run - fit on the
            # fly as a last resort (degrades quality but never crashes).
            self._tfidf.fit(texts)
            self._tfidf_fitted = True

        vecs = self._tfidf.transform(texts).toarray()
        return vecs
