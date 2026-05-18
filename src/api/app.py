"""FastAPI application factory"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.api.routes import router, set_rag_pipeline
from src.indexing.index_manager import IndexManager
from src.retrieval.multi_index_retriever import MultiIndexRetriever
from src.generation.llm_handler import get_llm_handler
from src.chat.rag_pipeline import RAGPipeline
from src.config import API_PORT, DEBUG

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG pipeline on startup"""
    try:
        logger.info("Initializing RAG pipeline...")

        indices, metadata, success = IndexManager.load_indices()

        if not success or not indices:
            logger.warning(
                "No indices found. Please build indices using /api/rebuild-indices"
            )
        else:
            logger.info(f"Loaded {len(indices)} indices")

            llm_handler = get_llm_handler()

            if not llm_handler.health_check():
                logger.error("LLM backend not reachable. Check GROQ_API_KEY or Ollama.")
            else:
                logger.info(f"LLM ready: {llm_handler.model}")
                retriever = MultiIndexRetriever(indices, metadata)
                rag_pipeline = RAGPipeline(retriever, llm_handler)
                set_rag_pipeline(rag_pipeline)
                logger.info("RAG pipeline initialized successfully")

    except Exception as e:
        logger.error(f"Error initializing RAG pipeline: {e}")

    yield


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""

    app = FastAPI(
        title="Multi-Indexing RAG Chatbot",
        description="Retrieval-Augmented Generation chatbot with multi-indexing",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routes
    app.include_router(router, prefix="/api", tags=["chat"])

    # Serve static UI
    static_dir = Path(__file__).parent.parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def root():
        index = static_dir / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {
            "message": "Multi-Indexing RAG Chatbot API",
            "docs": "/docs",
            "health": "/api/health",
            "chat": "/api/chat",
        }

    return app


if __name__ == "__main__":
    import uvicorn

    app = create_app()

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=API_PORT,
        log_level="info" if not DEBUG else "debug",
    )
