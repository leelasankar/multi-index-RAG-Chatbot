"""FastAPI routes for RAG chatbot"""

import logging
from fastapi import APIRouter, HTTPException
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    StatsResponse,
    SourceInfo,
)
from src.chat.rag_pipeline import RAGPipeline
from src.generation.llm_handler import OllamaLLMHandler
from src.retrieval.multi_index_retriever import MultiIndexRetriever
from src.indexing.index_manager import IndexManager

logger = logging.getLogger(__name__)

router = APIRouter()

# Global variables (will be initialized in app startup)
rag_pipeline: RAGPipeline = None


def set_rag_pipeline(pipeline: RAGPipeline):
    """Set the RAG pipeline (called during app startup)"""
    global rag_pipeline
    rag_pipeline = pipeline


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        llm_handler = OllamaLLMHandler()
        ollama_connected = llm_handler.health_check()

        indices_info = IndexManager.get_indices_info()
        indices_available = indices_info is not None and len(indices_info) > 0

        return HealthResponse(
            status="healthy",
            ollama_connected=ollama_connected,
            indices_available=indices_available,
            message="RAG chatbot is ready" if ollama_connected and indices_available else "Some components are not available",
        )
    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint - process query and return response with sources"""
    try:
        if not rag_pipeline:
            raise HTTPException(
                status_code=503,
                detail="RAG pipeline not initialized. Build indices first.",
            )

        if not request.query or len(request.query.strip()) == 0:
            raise HTTPException(
                status_code=400, detail="Query cannot be empty"
            )

        logger.info(f"Chat request: {request.query}")

        # Process query
        result = rag_pipeline.process(
            query=request.query,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
        )

        # Convert to response format
        sources = [
            SourceInfo(
                source=s["source"],
                chunk_id=s["chunk_id"],
                relevance=s["relevance"],
            )
            for s in result["sources"]
        ]

        return ChatResponse(
            response=result["response"],
            sources=sources,
            num_documents=result["num_documents"],
            query=request.query,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get pipeline statistics"""
    try:
        if not rag_pipeline:
            raise HTTPException(
                status_code=503, detail="RAG pipeline not initialized"
            )

        stats = rag_pipeline.get_pipeline_stats()

        return StatsResponse(
            num_indices=stats["retriever"]["num_indices"],
            total_chunks=stats["retriever"]["total_chunks"],
            chunks_per_index=stats["retriever"]["chunks_per_index"],
            llm_model=stats["llm_model"],
            llm_temperature=stats["llm_temperature"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rebuild-indices")
async def rebuild_indices(documents_dir: str = "./data/documents"):
    """Rebuild indices from documents directory"""
    try:
        from src.indexing.index_builder import FAISSIndexBuilder
        from src.config import NUM_INDICES

        logger.info(f"Rebuilding indices from {documents_dir}")

        # Build new indices
        builder = FAISSIndexBuilder(num_indices=NUM_INDICES)
        indices, metadata = builder.build_indices(documents_dir)

        if not indices:
            raise HTTPException(
                status_code=400, detail="Failed to build indices"
            )

        # Save indices
        success = IndexManager.save_indices(indices, metadata)

        if not success:
            raise HTTPException(
                status_code=500, detail="Failed to save indices"
            )

        # Update global pipeline
        llm_handler = OllamaLLMHandler()
        retriever = MultiIndexRetriever(indices, metadata)
        global rag_pipeline
        rag_pipeline = RAGPipeline(retriever, llm_handler)

        logger.info("Indices rebuilt successfully")

        return {
            "status": "success",
            "num_indices": len(indices),
            "total_chunks": sum(m["num_chunks"] for m in metadata),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Rebuild indices error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
