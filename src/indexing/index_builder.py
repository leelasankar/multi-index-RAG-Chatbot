"""Index Builder — pure NumPy vector store (no FAISS, no C extensions)"""

import logging
import numpy as np
from typing import List, Tuple, Dict
from src.indexing.embeddings import EmbeddingGenerator
from src.document_loader import DocumentLoader, TextChunker
from src.config import NUM_INDICES

logger = logging.getLogger(__name__)


class NumpyIndex:
    """Lightweight vector index backed by NumPy (L2 similarity search)."""

    def __init__(self):
        self.vectors: np.ndarray = np.empty((0, 0), dtype="float32")

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.where(norms == 0, 1.0, norms)

    def add(self, embeddings: np.ndarray):
        self.vectors = self._normalize(embeddings.astype("float32"))

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (distances, indices) arrays shaped (1, k), like FAISS.
        Distances are squared L2 on unit-normalized vectors, so cosine_sim = 1 - dist/2."""
        if self.vectors.shape[0] == 0:
            return np.array([[]], dtype="float32"), np.array([[]], dtype="int64")
        q = self._normalize(query)
        diff = self.vectors - q[0]
        dists = np.sum(diff ** 2, axis=1)
        k = min(k, len(dists))
        idx = np.argpartition(dists, k - 1)[:k]
        idx = idx[np.argsort(dists[idx])]
        return dists[idx].reshape(1, -1), idx.reshape(1, -1).astype("int64")


class FAISSIndexBuilder:
    """Build multiple NumpyIndex shards (drop-in FAISS replacement)."""

    def __init__(self, num_indices: int = NUM_INDICES):
        self.num_indices = num_indices
        self.embedding_gen = EmbeddingGenerator()
        self.indices: List[NumpyIndex] = []
        self.metadata: List[Dict] = []

    def build_indices(self, documents_dir: str) -> Tuple[List[NumpyIndex], List[Dict]]:
        logger.info("Loading documents...")
        documents = DocumentLoader.load_all_documents(documents_dir)
        if not documents:
            logger.warning("No documents found")
            return [], []

        logger.info("Creating chunks...")
        chunks_with_meta = TextChunker.create_chunks_with_metadata(documents)
        if not chunks_with_meta:
            logger.warning("No chunks created")
            return [], []

        logger.info(f"Generating embeddings for {len(chunks_with_meta)} chunks...")
        chunks_text = [c[0] for c in chunks_with_meta]
        embeddings = self.embedding_gen.generate_embeddings_batch(chunks_text)

        invalid_count = sum(1 for e in embeddings if e is None)
        if invalid_count > 0:
            logger.warning(
                f"Failed to embed {invalid_count}/{len(embeddings)} chunks "
                f"({100 * invalid_count / len(embeddings):.1f}% dropped)"
            )
        valid_chunks = [
            (chunk, emb)
            for chunk, emb in zip(chunks_with_meta, embeddings)
            if emb is not None
        ]
        if not valid_chunks:
            logger.error("No valid embeddings generated")
            return [], []

        logger.info(f"Successfully generated {len(valid_chunks)} embeddings")

        chunks_per_index = max(1, (len(valid_chunks) + self.num_indices - 1) // self.num_indices)
        indices, metadata = [], []

        for idx in range(self.num_indices):
            start = idx * chunks_per_index
            end = min(start + chunks_per_index, len(valid_chunks))
            shard = valid_chunks[start:end]
            if not shard:
                break

            index = NumpyIndex()
            index.add(np.array([c[1] for c in shard], dtype="float32"))

            index_meta = {
                "index_id": idx,
                "num_chunks": len(shard),
                "chunks": [
                    {"text": c[0][0], "source": c[0][1], "chunk_id": c[0][2]}
                    for c in shard
                ],
            }
            indices.append(index)
            metadata.append(index_meta)
            logger.info(f"Index {idx}: {len(shard)} chunks")

        self.indices = indices
        self.metadata = metadata
        return indices, metadata

    def get_total_chunks(self) -> int:
        return sum(m["num_chunks"] for m in self.metadata)

    def get_indices_info(self) -> List[Dict]:
        return [{"index_id": m["index_id"], "num_chunks": m["num_chunks"]} for m in self.metadata]
