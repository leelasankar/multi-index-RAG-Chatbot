"""Embeddings module using Ollama"""

import logging
import numpy as np
from typing import List, Optional
from src.generation.llm_handler import OllamaEmbeddings
from src.config import OLLAMA_API_URL, OLLAMA_EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate embeddings for documents and queries"""

    def __init__(
        self,
        api_url: str = OLLAMA_API_URL,
        model: str = OLLAMA_EMBEDDING_MODEL,
    ):
        self.embeddings = OllamaEmbeddings(api_url, model)
        self.embedding_cache = {}

    def generate_embedding(self, text: str) -> Optional[List[float]]:
        """
        Generate embedding for text

        Args:
            text: Text to embed

        Returns:
            Embedding vector or None if failed
        """
        if not text or not text.strip():
            return None

        # Check cache
        if text in self.embedding_cache:
            return self.embedding_cache[text]

        try:
            embedding = self.embeddings.embed_text(text)
            if embedding:
                self.embedding_cache[text] = embedding
                return embedding
            return None
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return None

    def generate_embeddings_batch(
        self, texts: List[str], cache: bool = True
    ) -> List[Optional[List[float]]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of texts to embed
            cache: Whether to use/update cache

        Returns:
            List of embedding vectors
        """
        embeddings = []
        for text in texts:
            if cache and text in self.embedding_cache:
                embeddings.append(self.embedding_cache[text])
            else:
                embedding = self.generate_embedding(text)
                embeddings.append(embedding)

        return embeddings

    def similarity_score(
        self,
        embedding1: List[float],
        embedding2: List[float],
    ) -> float:
        """Calculate cosine similarity between two embeddings"""
        if not embedding1 or not embedding2:
            return 0.0

        arr1 = np.array(embedding1)
        arr2 = np.array(embedding2)

        # Normalize
        arr1_norm = arr1 / (np.linalg.norm(arr1) + 1e-10)
        arr2_norm = arr2 / (np.linalg.norm(arr2) + 1e-10)

        # Cosine similarity
        similarity = np.dot(arr1_norm, arr2_norm)
        return float(similarity)

    def clear_cache(self):
        """Clear embedding cache"""
        self.embedding_cache.clear()
        logger.info("Embedding cache cleared")
