"""Multi-Index Async Retriever"""

import logging
import asyncio
import numpy as np
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from src.indexing.embeddings import EmbeddingGenerator
from src.config import TOP_K_PER_INDEX

logger = logging.getLogger(__name__)


class MultiIndexRetriever:
    """Query multiple FAISS indices concurrently"""

    def __init__(
        self,
        indices: List,
        metadata: List[Dict],
        top_k: int = TOP_K_PER_INDEX,
    ):
        self.indices = indices
        self.metadata = metadata
        self.top_k = top_k
        self.embedding_gen = EmbeddingGenerator()

    def search_single_index(
        self, query_embedding: List[float], index_id: int
    ) -> List[Tuple[float, Dict]]:
        """Search in a single index"""
        try:
            if index_id >= len(self.indices):
                return []

            index = self.indices[index_id]
            query_array = np.array([query_embedding]).astype("float32")

            distances, indices = index.search(query_array, self.top_k)

            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx >= 0 and idx < len(self.metadata[index_id]["chunks"]):
                    chunk_meta = self.metadata[index_id]["chunks"][idx]
                    results.append((float(dist), chunk_meta))

            return results

        except Exception as e:
            logger.error(f"Error searching index {index_id}: {e}")
            return []

    async def search_all_indices_async(
        self, query_embedding: List[float]
    ) -> List[Tuple[float, Dict]]:
        """
        Search all indices concurrently using async

        Returns:
            List of (distance, metadata) tuples
        """
        loop = asyncio.get_event_loop()

        with ThreadPoolExecutor() as executor:
            tasks = [
                loop.run_in_executor(
                    executor,
                    self.search_single_index,
                    query_embedding,
                    idx,
                )
                for idx in range(len(self.indices))
            ]

            results_by_index = await asyncio.gather(*tasks)

        # Aggregate results from all indices
        all_results = []
        for results in results_by_index:
            all_results.extend(results)

        # Sort by distance (lower is better for L2)
        all_results.sort(key=lambda x: x[0])

        return all_results

    def search_all_indices_sync(
        self, query_embedding: List[float]
    ) -> List[Tuple[float, Dict]]:
        """
        Search all indices sequentially (synchronous)

        Returns:
            List of (distance, metadata) tuples
        """
        all_results = []

        for idx in range(len(self.indices)):
            results = self.search_single_index(query_embedding, idx)
            all_results.extend(results)

        # Sort by distance (lower is better for L2)
        all_results.sort(key=lambda x: x[0])

        return all_results

    async def retrieve_async(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query (async)

        Args:
            query: Query text
            top_k: Number of results to return (default: total from all indices)

        Returns:
            List of retrieved documents with metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_gen.generate_embedding(query)
        if not query_embedding:
            logger.error("Failed to generate query embedding")
            return []

        # Search all indices async
        results = await self.search_all_indices_async(query_embedding)

        # Limit results
        if top_k:
            results = results[:top_k]

        # Convert distances to similarity scores
        # Vectors are L2-normalized, so cosine_sim = 1 - squared_L2/2 (range 0..1)
        retrieved = []
        for dist, meta in results:
            similarity = float(max(0.0, 1.0 - dist / 2.0))
            retrieved.append({
                "text": meta["text"],
                "source": meta["source"],
                "chunk_id": meta["chunk_id"],
                "distance": float(dist),
                "similarity": float(similarity),
            })

        return retrieved

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query (sync)

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of retrieved documents with metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_gen.generate_embedding(query)
        if not query_embedding:
            logger.error("Failed to generate query embedding")
            return []

        # Search all indices
        results = self.search_all_indices_sync(query_embedding)

        # Limit results
        if top_k:
            results = results[:top_k]

        # Convert distances to similarity scores
        # Vectors are L2-normalized, so cosine_sim = 1 - squared_L2/2 (range 0..1)
        retrieved = []
        for dist, meta in results:
            similarity = float(max(0.0, 1.0 - dist / 2.0))
            retrieved.append({
                "text": meta["text"],
                "source": meta["source"],
                "chunk_id": meta["chunk_id"],
                "distance": float(dist),
                "similarity": float(similarity),
            })

        return retrieved

    def get_retriever_stats(self) -> Dict:
        """Get statistics about the retriever"""
        total_chunks = sum(meta["num_chunks"] for meta in self.metadata)
        return {
            "num_indices": len(self.indices),
            "total_chunks": total_chunks,
            "chunks_per_index": [
                meta["num_chunks"] for meta in self.metadata
            ],
        }
