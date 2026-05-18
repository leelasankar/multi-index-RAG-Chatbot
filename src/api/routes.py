"""FastAPI routes for RAG chatbot"""

import asyncio
import logging
import shutil
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse
from src.config import DOCUMENTS_DIR
from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    StatsResponse,
    SourceInfo,
)
from src.chat.rag_pipeline import RAGPipeline
from src.generation.llm_handler import get_llm_handler
from src.retrieval.multi_index_retriever import MultiIndexRetriever
from src.indexing.index_manager import IndexManager

logger = logging.getLogger(__name__)

router = APIRouter()

# Global variables (will be initialized in app startup)
rag_pipeline: RAGPipeline = None
_pipeline_lock = asyncio.Lock()


def set_rag_pipeline(pipeline: RAGPipeline):
    """Set the RAG pipeline (called during app startup)"""
    global rag_pipeline
    rag_pipeline = pipeline


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        llm_handler = get_llm_handler()
        llm_connected = llm_handler.health_check()

        indices_info = IndexManager.get_indices_info()
        indices_available = indices_info is not None and len(indices_info) > 0

        return HealthResponse(
            status="healthy",
            ollama_connected=llm_connected,
            indices_available=indices_available,
            message="RAG chatbot is ready" if llm_connected and indices_available else "Some components are not available",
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

        # Process query (use async)
        result = await rag_pipeline.process_async(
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


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat endpoint — returns SSE tokens as they generate"""
    if not rag_pipeline:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized. Build indices first.")
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    async def generate():
        try:
            # Retrieve and rerank docs (fast, non-streaming)
            retrieved = rag_pipeline.retriever.retrieve(request.query, request.top_k)
            filtered  = rag_pipeline.reranker.filter_by_threshold(retrieved, request.similarity_threshold)

            if not filtered:
                yield f"data: {json.dumps({'token': 'No relevant documents found for your query.', 'done': False})}\n\n"
                yield f"data: {json.dumps({'sources': [], 'done': True})}\n\n"
                return

            reranked = rag_pipeline.reranker.rerank_by_score(filtered)
            reranked = rag_pipeline.reranker.deduplicate(reranked)
            context, _ = rag_pipeline.context_processor.build_context(reranked)
            prompt     = rag_pipeline.context_processor.build_prompt(request.query, context)
            sources    = rag_pipeline.reranker.get_source_links(reranked)

            # Stream tokens from LLM (Groq or Ollama)
            for token in rag_pipeline.llm_handler.stream_generate(prompt, max_tokens=512):
                yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"

            yield f"data: {json.dumps({'sources': sources, 'done': True})}\n\n"

        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"data: {json.dumps({'token': f'Error: {str(e)}', 'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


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


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document (PDF, TXT, MD) to the documents directory"""
    allowed = {".pdf", ".txt", ".md"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{suffix}' not supported. Use PDF, TXT, or MD.",
        )

    dest = Path(DOCUMENTS_DIR) / file.filename
    try:
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    logger.info(f"Uploaded: {file.filename}")
    return {"filename": file.filename, "status": "saved"}


@router.post("/rebuild-indices")
async def rebuild_indices(documents_dir: str = Query("./data/documents")):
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
                status_code=400, detail="Failed to build indices — no documents found or embedding failed"
            )

        # Save indices
        success = IndexManager.save_indices(indices, metadata)

        if not success:
            raise HTTPException(
                status_code=500, detail="Failed to save indices"
            )

        # Update global pipeline with lock to prevent race conditions
        async with _pipeline_lock:
            global rag_pipeline
            llm_handler = get_llm_handler()
            retriever = MultiIndexRetriever(indices, metadata)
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
