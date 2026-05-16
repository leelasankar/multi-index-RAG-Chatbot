"""FastAPI application factory"""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router, set_rag_pipeline
from src.indexing.index_manager import IndexManager
from src.retrieval.multi_index_retriever import MultiIndexRetriever
from src.generation.llm_handler import OllamaLLMHandler
from src.chat.rag_pipeline import RAGPipeline
from src.config import API_PORT, DEBUG

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""

    app = FastAPI(
        title="Multi-Indexing RAG Chatbot",
        description="Retrieval-Augmented Generation chatbot with multi-indexing",
        version="0.1.0",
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

    @app.on_event("startup")
    async def startup_event():
        """Initialize RAG pipeline on startup"""
        try:
            logger.info("Initializing RAG pipeline...")

            # Load indices
            indices, metadata, success = IndexManager.load_indices()

            if not success or not indices:
                logger.warning(
                    "No indices found. Please build indices using /api/rebuild-indices"
                )
                return

            logger.info(f"Loaded {len(indices)} indices")

            # Initialize RAG pipeline
            llm_handler = OllamaLLMHandler()

            # Check Ollama connection
            if not llm_handler.health_check():
                logger.error(
                    "Ollama is not running. Start Ollama before using the chatbot."
                )
                return

            logger.info("Ollama connected successfully")

            retriever = MultiIndexRetriever(indices, metadata)
            rag_pipeline = RAGPipeline(retriever, llm_handler)

            # Set global pipeline
            set_rag_pipeline(rag_pipeline)

            logger.info("RAG pipeline initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing RAG pipeline: {e}")

    @app.get("/")
    async def root():
        """Root endpoint"""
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
