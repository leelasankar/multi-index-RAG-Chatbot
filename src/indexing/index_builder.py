"""FAISS Index Builder for multi-indexing"""

import logging
import numpy as np
import faiss
from typing import List, Tuple, Optional, Dict
from src.indexing.embeddings import EmbeddingGenerator
from src.document_loader import DocumentLoader, TextChunker
from src.config import NUM_INDICES, EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)


class FAISSIndexBuilder:
    """Build multiple FAISS indices"""

    def __init__(self, num_indices: int = NUM_INDICES):
        self.num_indices = num_indices
        self.embedding_gen = EmbeddingGenerator()
        self.indices = []
        self.metadata = []

    def build_indices(
        self,
        documents_dir: str,
    ) -> Tuple[List[faiss.IndexFlatL2], List[Dict]]:
        """
        Build multiple FAISS indices from documents

        Args:
            documents_dir: Directory containing documents

        Returns:
            Tuple of (list of FAISS indices, list of metadata)
        """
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
        chunks_text = [chunk[0] for chunk in chunks_with_meta]
        embeddings = self.embedding_gen.generate_embeddings_batch(chunks_text)

        # Filter out None embeddings
        valid_chunks = [
            (chunk, emb)
            for chunk, emb in zip(chunks_with_meta, embeddings)
            if emb is not None
        ]

        if not valid_chunks:
            logger.error("No valid embeddings generated")
            return [], []

        logger.info(f"Successfully generated {len(valid_chunks)} embeddings")

        # Split chunks across indices
        chunks_per_index = len(valid_chunks) // self.num_indices
        if len(valid_chunks) % self.num_indices != 0:
            chunks_per_index += 1

        indices = []
        metadata = []

        for idx in range(self.num_indices):
            start_idx = idx * chunks_per_index
            end_idx = min((idx + 1) * chunks_per_index, len(valid_chunks))

            index_chunks = valid_chunks[start_idx:end_idx]

            if not index_chunks:
                logger.warning(f"No chunks for index {idx}")
                continue

            # Create FAISS index
            index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)

            # Add embeddings to index
            embeddings_array = np.array(
                [chunk[1] for chunk in index_chunks]
            ).astype("float32")
            index.add(embeddings_array)

            # Store metadata
            index_meta = {
                "index_id": idx,
                "num_chunks": len(index_chunks),
                "chunks": [
                    {
                        "text": chunk[0][0],
                        "source": chunk[0][1],
                        "chunk_id": chunk[0][2],
                    }
                    for chunk in index_chunks
                ],
            }

            indices.append(index)
            metadata.append(index_meta)

            logger.info(
                f"Index {idx}: Created with {len(index_chunks)} chunks"
            )

        self.indices = indices
        self.metadata = metadata

        return indices, metadata

    def search(
        self, query_embedding: List[float], index_id: int, k: int = 5
    ) -> List[Tuple[float, Dict]]:
        """
        Search in a specific index

        Args:
            query_embedding: Query embedding vector
            index_id: Index to search in
            k: Number of results to return

        Returns:
            List of (distance, metadata) tuples
        """
        if index_id >= len(self.indices):
            logger.error(f"Index {index_id} not found")
            return []

        index = self.indices[index_id]
        query_array = np.array([query_embedding]).astype("float32")

        distances, indices = index.search(query_array, k)

        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.metadata[index_id]["chunks"]):
                chunk_meta = self.metadata[index_id]["chunks"][idx]
                results.append((float(dist), chunk_meta))

        return results

    def get_total_chunks(self) -> int:
        """Get total number of chunks across all indices"""
        total = 0
        for meta in self.metadata:
            total += meta["num_chunks"]
        return total

    def get_indices_info(self) -> List[Dict]:
        """Get information about all indices"""
        info = []
        for meta in self.metadata:
            info.append({
                "index_id": meta["index_id"],
                "num_chunks": meta["num_chunks"],
            })
        return info
