"""RAG Pipeline - orchestrates the entire RAG flow"""

import logging
import asyncio
from typing import Dict, List, Optional
from src.retrieval.multi_index_retriever import MultiIndexRetriever
from src.retrieval.reranker import DocumentReranker
from src.retrieval.context_processor import ContextProcessor
from src.generation.llm_handler import OllamaLLMHandler
from src.config import SIMILARITY_THRESHOLD, TOP_K_PER_INDEX

logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG pipeline"""

    def __init__(
        self,
        retriever: MultiIndexRetriever,
        llm_handler: OllamaLLMHandler,
    ):
        self.retriever = retriever
        self.llm_handler = llm_handler
        self.reranker = DocumentReranker()
        self.context_processor = ContextProcessor()

    async def process_async(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> Dict:
        """
        Process query end-to-end (async)

        Returns:
            Dict with response and sources
        """
        logger.info(f"Processing query (async): {query}")

        # Step 1: Retrieve documents from all indices
        logger.info("Step 1: Retrieving documents...")
        retrieved = await self.retriever.retrieve_async(query, top_k)

        if not retrieved:
            logger.warning("No documents retrieved")
            return {
                "response": "No relevant documents found.",
                "sources": [],
                "num_documents": 0,
            }

        # Step 2: Filter by similarity threshold
        logger.info("Step 2: Filtering by similarity threshold...")
        filtered = self.reranker.filter_by_threshold(
            retrieved, similarity_threshold
        )

        if not filtered:
            logger.warning(
                f"No documents above threshold {similarity_threshold}"
            )
            return {
                "response": (
                    f"Found documents but none met "
                    f"relevance threshold ({similarity_threshold})."
                ),
                "sources": [],
                "num_documents": 0,
            }

        # Step 3: Rerank documents
        logger.info("Step 3: Reranking documents...")
        reranked = self.reranker.rerank_by_score(filtered)
        reranked = self.reranker.deduplicate(reranked)

        # Step 4: Build context
        logger.info("Step 4: Building context...")
        context, sources = self.context_processor.build_context(reranked)

        # Step 5: Build prompt
        logger.info("Step 5: Building prompt...")
        prompt = self.context_processor.build_prompt(query, context)

        # Step 6: Generate response
        logger.info("Step 6: Generating response...")
        response = self.llm_handler.generate(prompt)

        # Format sources
        source_links = self.reranker.get_source_links(reranked)

        result = {
            "response": response,
            "sources": source_links,
            "num_documents": len(reranked),
            "query": query,
        }

        logger.info("Query processing complete")
        return result

    def process(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> Dict:
        """
        Process query end-to-end (sync)

        Returns:
            Dict with response and sources
        """
        logger.info(f"Processing query: {query}")

        # Step 1: Retrieve documents from all indices
        logger.info("Step 1: Retrieving documents...")
        retrieved = self.retriever.retrieve(query, top_k)

        if not retrieved:
            logger.warning("No documents retrieved")
            return {
                "response": "No relevant documents found.",
                "sources": [],
                "num_documents": 0,
            }

        # Step 2: Filter by similarity threshold
        logger.info("Step 2: Filtering by similarity threshold...")
        filtered = self.reranker.filter_by_threshold(
            retrieved, similarity_threshold
        )

        if not filtered:
            logger.warning(
                f"No documents above threshold {similarity_threshold}"
            )
            return {
                "response": (
                    f"Found documents but none met "
                    f"relevance threshold ({similarity_threshold})."
                ),
                "sources": [],
                "num_documents": 0,
            }

        # Step 3: Rerank documents
        logger.info("Step 3: Reranking documents...")
        reranked = self.reranker.rerank_by_score(filtered)
        reranked = self.reranker.deduplicate(reranked)

        # Step 4: Build context
        logger.info("Step 4: Building context...")
        context, sources = self.context_processor.build_context(reranked)

        # Step 5: Build prompt
        logger.info("Step 5: Building prompt...")
        prompt = self.context_processor.build_prompt(query, context)

        # Step 6: Generate response
        logger.info("Step 6: Generating response...")
        response = self.llm_handler.generate(prompt)

        # Format sources
        source_links = self.reranker.get_source_links(reranked)

        result = {
            "response": response,
            "sources": source_links,
            "num_documents": len(reranked),
            "query": query,
        }

        logger.info("Query processing complete")
        return result

    def get_pipeline_stats(self) -> Dict:
        """Get pipeline statistics"""
        retriever_stats = self.retriever.get_retriever_stats()

        return {
            "retriever": retriever_stats,
            "llm_model": self.llm_handler.model,
            "llm_temperature": self.llm_handler.temperature,
        }
