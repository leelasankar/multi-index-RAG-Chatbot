"""Context processor for formatting retrieved information"""

import logging
from typing import List, Dict, Tuple
from src.config import CONTEXT_WINDOW

logger = logging.getLogger(__name__)


class ContextProcessor:
    """Process and format context for LLM"""

    @staticmethod
    def build_context(
        documents: List[Dict], max_length: int = CONTEXT_WINDOW
    ) -> Tuple[str, List[Dict]]:
        """
        Build context string from retrieved documents

        Returns:
            Tuple of (context_string, source_links)
        """
        context_parts = []
        total_length = 0
        sources = []

        for i, doc in enumerate(documents, 1):
            required_keys = {'text', 'source', 'chunk_id', 'similarity'}
            if not required_keys.issubset(doc.keys()):
                logger.warning(f"Document {i} missing keys: {required_keys - doc.keys()}, skipping")
                continue
            # Format each document
            doc_str = (
                f"[Document {i}]\n"
                f"Source: {doc['source']}\n"
                f"Content: {doc['text']}\n"
                f"---\n"
            )

            if total_length + len(doc_str) > max_length:
                logger.info(
                    f"Context limit reached at {len(context_parts)} documents"
                )
                break

            context_parts.append(doc_str)
            total_length += len(doc_str)

            # Track source
            sources.append({
                "source": doc["source"],
                "chunk_id": doc["chunk_id"],
                "relevance_score": doc["similarity"],
            })

        context = "\n".join(context_parts)

        logger.info(
            f"Built context with {len(context_parts)} documents "
            f"({total_length} chars)"
        )

        return context, sources

    @staticmethod
    def build_prompt(
        query: str, context: str, system_prompt: str = None
    ) -> str:
        """
        Build complete prompt for LLM

        Args:
            query: User query
            context: Retrieved context
            system_prompt: Optional system prompt

        Returns:
            Complete prompt string
        """
        if not system_prompt:
            system_prompt = (
                "You are a helpful assistant. Answer the user's question "
                "based on the provided context. If the context doesn't contain "
                "the answer, say so clearly."
            )

        prompt = f"""{system_prompt}

CONTEXT:
{context}

USER QUERY:
{query}

ANSWER:"""

        return prompt

    @staticmethod
    def truncate_text(text: str, max_length: int) -> str:
        """Truncate text to max length"""
        if len(text) <= max_length:
            return text

        return text[:max_length] + "..."

    @staticmethod
    def format_sources_markdown(sources: List[Dict]) -> str:
        """Format sources as markdown"""
        md = "\n## Sources\n\n"

        for i, source in enumerate(sources, 1):
            md += (
                f"{i}. **{source['source']}** "
                f"(Chunk {source['chunk_id']}, "
                f"Relevance: {source['relevance_score']:.1%})\n"
            )

        return md
