"""Script to run the FastAPI server"""

import logging
import os
import sys
from pathlib import Path

# Set before any torch/sentence_transformers import to avoid CUDA hang on Windows
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Add project root to path so `src` package is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from src.config import API_PORT, API_HOST, DEBUG

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Run the FastAPI server"""
    try:
        from src.api.app import create_app

        logger.info("Creating FastAPI application...")
        app = create_app()

        logger.info(f"Starting server on {API_HOST}:{API_PORT}")
        logger.info("API documentation available at http://localhost:8000/docs")

        port = int(os.environ.get("PORT", API_PORT))  # Render sets $PORT
        uvicorn.run(
            app,
            host=API_HOST,
            port=port,
            log_level="debug" if DEBUG else "info",
        )

    except Exception as e:
        logger.error(f"Error starting server: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
