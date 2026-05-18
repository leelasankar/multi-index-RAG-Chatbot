"""Script to build FAISS indices from documents"""

import logging
import sys
from pathlib import Path

# Add project root to path so `src` package is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Build indices from documents"""
    try:
        from src.indexing.index_builder import FAISSIndexBuilder
        from src.indexing.index_manager import IndexManager
        from src.config import NUM_INDICES, DOCUMENTS_DIR

        logger.info("Starting index building process...")

        # Verify documents directory exists
        if not Path(DOCUMENTS_DIR).exists():
            logger.error(f"Documents directory not found: {DOCUMENTS_DIR}")
            logger.info("Creating empty documents directory")
            Path(DOCUMENTS_DIR).mkdir(parents=True, exist_ok=True)
            logger.error("Please add documents to the documents/ folder")
            return False

        # Count documents
        doc_count = len(list(Path(DOCUMENTS_DIR).glob("*.*")))
        if doc_count == 0:
            logger.warning(
                f"No documents found in {DOCUMENTS_DIR}"
            )
            logger.info("Add PDF, TXT, or MD files to start indexing")
            return False

        logger.info(f"Found {doc_count} document(s)")

        # Build indices
        logger.info(f"Building {NUM_INDICES} indices...")
        builder = FAISSIndexBuilder(num_indices=NUM_INDICES)
        indices, metadata = builder.build_indices(str(DOCUMENTS_DIR))

        if not indices:
            logger.error("Failed to build indices")
            return False

        logger.info(f"Successfully built {len(indices)} indices")

        # Save indices
        logger.info("Saving indices...")
        success = IndexManager.save_indices(indices, metadata)

        if not success:
            logger.error("Failed to save indices")
            return False

        logger.info("Indices saved successfully")

        # Print statistics
        logger.info("\n" + "="*50)
        logger.info("Index Building Summary")
        logger.info("="*50)
        logger.info(f"Number of indices: {len(indices)}")
        logger.info(f"Total chunks: {builder.get_total_chunks()}")

        for info in builder.get_indices_info():
            logger.info(
                f"  Index {info['index_id']}: "
                f"{info['num_chunks']} chunks"
            )

        logger.info("="*50)
        logger.info("Index building complete!")
        logger.info("You can now start the API server with: python scripts/serve.py")

        return True

    except Exception as e:
        logger.error(f"Error building indices: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
