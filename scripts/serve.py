"""Script to run the FastAPI server"""

import logging
import sys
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

        uvicorn.run(
            app,
            host=API_HOST,
            port=API_PORT,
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
