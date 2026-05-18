"""Embeddings via Ollama (nomic-embed-text) — no PyTorch/CUDA dependency"""

import logging
import numpy as np
import requests
from typing import List, Optional
from src.config import OLLAMA_API_URL, OLLAMA_EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# nomic-embed-text produces 768-dim vectors; override config if needed
_EMBED_URL = f"{OLLAMA_API_URL}/api/embeddings"


class EmbeddingGenerator:
    """Generate embeddings via Ollama nomic-embed-text (CPU, no torch needed)"""

    def __init__(self, *args, **kwargs):
        self.embedding_cache: dict = {}
        self.model = OLLAMA_EMBEDDING_MODEL
        logger.info(f"EmbeddingGenerator using Ollama model: {self.model}")

    def generate_embedding(self, text: str) -> Optional[List[float]]:
        if not text or not text.strip():
            return None
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        try:
            r = requests.post(
                _EMBED_URL,
                json={"model": self.model, "prompt": text},
                timeout=60,
            )
            if r.status_code != 200:
                logger.error(f"Ollama embed error {r.status_code}: {r.text[:200]}")
                return None
            result = r.json().get("embedding", [])
            self.embedding_cache[text] = result
            return result
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return None

    def generate_embeddings_batch(
        self, texts: List[str], cache: bool = True
    ) -> List[Optional[List[float]]]:
        uncached = [t for t in texts if t not in self.embedding_cache]
        if uncached:
            logger.info(f"Generating {len(uncached)} embeddings via Ollama…")
            for i, text in enumerate(uncached):
                emb = self.generate_embedding(text)
                if (i + 1) % 10 == 0:
                    logger.info(f"  {i + 1}/{len(uncached)} embeddings done")
            logger.info("All embeddings generated")
        return [self.embedding_cache.get(t) for t in texts]

    def similarity_score(self, e1: List[float], e2: List[float]) -> float:
        if not e1 or not e2:
            return 0.0
        a, b = np.array(e1), np.array(e2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

    def clear_cache(self):
        self.embedding_cache.clear()
