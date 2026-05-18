"""Embeddings using sentence-transformers (no Ollama / no GPU needed)"""

import logging
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformer model all-MiniLM-L6-v2 (~22 MB)…")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding model ready")
    return _model


class EmbeddingGenerator:
    """Generate embeddings via sentence-transformers (CPU, lightweight)"""

    def __init__(self, *args, **kwargs):
        self.embedding_cache: dict = {}

    def generate_embedding(self, text: str) -> Optional[List[float]]:
        if not text or not text.strip():
            return None
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        try:
            model = _get_model()
            vec = model.encode(text, convert_to_numpy=True)
            result = vec.tolist()
            self.embedding_cache[text] = result
            return result
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return None

    def generate_embeddings_batch(self, texts: List[str], cache: bool = True) -> List[Optional[List[float]]]:
        uncached = [t for t in texts if t not in self.embedding_cache]
        if uncached:
            try:
                model = _get_model()
                vecs = model.encode(uncached, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
                for t, v in zip(uncached, vecs):
                    self.embedding_cache[t] = v.tolist()
            except Exception as e:
                logger.error(f"Batch embedding error: {e}")
        return [self.embedding_cache.get(t) for t in texts]

    def similarity_score(self, e1: List[float], e2: List[float]) -> float:
        if not e1 or not e2:
            return 0.0
        a, b = np.array(e1), np.array(e2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

    def clear_cache(self):
        self.embedding_cache.clear()
