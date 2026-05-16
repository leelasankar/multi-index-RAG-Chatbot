"""Reranker for filtering and scoring retrieved documents"""

import logging
from typing import List, Dict
from src.config import SIMILARITY_THRESHOLD

logger = logging.getLogger(__name__)


class DocumentReranker:
    """Rerank and filter retrieved documents"""

    @staticmethod
    def filter_by_threshold(
        documents: List[Dict], threshold: float = SIMILARITY_THRESHOLD
    ) -> List[Dict]:
        """
        Filter documents by similarity threshold

        Args:
            documents: Retrieved documents with similarity scores
            threshold: Minimum similarity score to keep

        Returns:
            Filtered documents
        """
        filtered = [
            doc for doc in documents if doc["similarity"] >= threshold
        ]

        logger.info(
            f"Filtered {len(documents)} docs to {len(filtered)} "
            f"(threshold: {threshold})"
        )

        return filtered

    @staticmethod
    def rerank_by_score(documents: List[Dict]) -> List[Dict]:
        """Rerank documents by similarity score (descending)"""
        return sorted(
            documents, key=lambda x: x["similarity"], reverse=True
        )

    @staticmethod
    def rerank_by_mmr(
        documents: List[Dict],
        lambda_param: float = 0.5,
    ) -> List[Dict]:
        """
        Maximal Marginal Relevance (MMR) reranking

        Balances relevance with diversity

        Args:
            documents: Retrieved documents
            lambda_param: Balance between relevance (1.0) and diversity (0.0)

        Returns:
            Reranked documents
        """
        if not documents:
            return documents

        if len(documents) <= 1:
            return documents

        reranked = [documents[0]]
        remaining = documents[1:]

        while remaining:
            best_idx = 0
            best_score = -1

            for i, doc in enumerate(remaining):
                relevance = doc["similarity"]
                min_diversity = 1.0

                # Calculate diversity (min similarity with already selected)
                for selected in reranked:
                    # Approximate diversity using text similarity
                    if selected["text"] != doc["text"]:
                        # Simple character overlap as diversity metric
                        overlap = len(
                            set(selected["text"])
                            & set(doc["text"])
                        ) / max(
                            len(set(selected["text"])),
                            len(set(doc["text"])),
                        )
                        min_diversity = min(min_diversity, 1 - overlap)

                mmr_score = lambda_param * relevance + (1 - lambda_param) * min_diversity

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            reranked.append(remaining.pop(best_idx))

        return reranked

    @staticmethod
    def deduplicate(documents: List[Dict]) -> List[Dict]:
        """Remove duplicate documents"""
        seen = set()
        deduplicated = []

        for doc in documents:
            doc_hash = hash(doc["text"])
            if doc_hash not in seen:
                seen.add(doc_hash)
                deduplicated.append(doc)

        logger.info(
            f"Deduplicated {len(documents)} docs to {len(deduplicated)}"
        )

        return deduplicated

    @staticmethod
    def format_for_context(
        documents: List[Dict], max_length: int = 2000
    ) -> str:
        """
        Format retrieved documents for LLM context

        Args:
            documents: Retrieved documents
            max_length: Maximum context length

        Returns:
            Formatted context string with source links
        """
        context = "Retrieved Documents:\n\n"
        total_length = 0
        doc_count = 0

        for i, doc in enumerate(documents, 1):
            source_info = f"[{i}] Source: {doc['source']} (Chunk: {doc['chunk_id']})\n"
            doc_text = f"Content: {doc['text'][:300]}...\n" if len(doc["text"]) > 300 else f"Content: {doc['text']}\n"
            score_info = f"Relevance: {doc['similarity']:.2%}\n\n"

            chunk = source_info + doc_text + score_info
            chunk_length = len(chunk)

            if total_length + chunk_length > max_length:
                logger.warning(
                    f"Context length exceeded, stopping at {doc_count} documents"
                )
                break

            context += chunk
            total_length += chunk_length
            doc_count += 1

        context += f"Total documents: {doc_count}"

        return context

    @staticmethod
    def get_source_links(documents: List[Dict]) -> List[Dict]:
        """Extract source information from documents"""
        sources = []
        seen = set()

        for doc in documents:
            source_key = f"{doc['source']}_{doc['chunk_id']}"
            if source_key not in seen:
                seen.add(source_key)
                sources.append({
                    "source": doc["source"],
                    "chunk_id": doc["chunk_id"],
                    "relevance": doc["similarity"],
                })

        return sources
