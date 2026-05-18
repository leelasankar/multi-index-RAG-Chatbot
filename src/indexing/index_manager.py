"""Index Manager for saving and loading FAISS indices"""

import logging
import json
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from src.config import INDICES_DIR

logger = logging.getLogger(__name__)


class IndexManager:
    """Manage saving and loading of FAISS indices"""

    @staticmethod
    def save_indices(
        indices: List,
        metadata: List[Dict],
        indices_dir: str = str(INDICES_DIR),
    ) -> bool:
        """
        Save indices and metadata to disk

        Args:
            indices: List of FAISS indices
            metadata: List of metadata dicts
            indices_dir: Directory to save indices

        Returns:
            True if successful, False otherwise
        """
        try:
            indices_path = Path(indices_dir)
            indices_path.mkdir(parents=True, exist_ok=True)

            # Save each index
            for idx, index in enumerate(indices):
                index_file = indices_path / f"index_{idx}.pkl"
                with open(index_file, "wb") as f:
                    pickle.dump(index, f)
                logger.info(f"Saved index {idx} to {index_file}")

            # Save metadata
            metadata_file = indices_path / "manifest.json"
            with open(metadata_file, "w") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Saved metadata to {metadata_file}")

            return True

        except Exception as e:
            logger.error(f"Error saving indices: {e}")
            return False

    @staticmethod
    def load_indices(
        indices_dir: str = str(INDICES_DIR),
    ) -> Tuple[List, List[Dict], bool]:
        """
        Load indices and metadata from disk

        Args:
            indices_dir: Directory containing saved indices

        Returns:
            Tuple of (indices, metadata, success)
        """
        try:
            indices_path = Path(indices_dir)

            if not indices_path.exists():
                logger.warning(f"Indices directory not found: {indices_dir}")
                return [], [], False

            # Load metadata first to know how many indices to load
            metadata_file = indices_path / "manifest.json"
            if not metadata_file.exists():
                logger.warning(f"Manifest file not found: {metadata_file}")
                return [], [], False

            with open(metadata_file, "r") as f:
                metadata = json.load(f)

            # Load each index
            indices = []
            for meta in metadata:
                idx = meta["index_id"]
                index_file = indices_path / f"index_{idx}.pkl"

                if not index_file.exists():
                    logger.warning(f"Index file not found: {index_file}")
                    continue

                with open(index_file, "rb") as f:
                    index = pickle.load(f)
                indices.append(index)
                logger.info(f"Loaded index {idx}")

            if len(indices) != len(metadata):
                logger.warning(
                    f"Loaded {len(indices)} indices but expected {len(metadata)}"
                )

            logger.info(f"Successfully loaded {len(indices)} indices")
            return indices, metadata, True

        except Exception as e:
            logger.error(f"Error loading indices: {e}")
            return [], [], False

    @staticmethod
    def indices_exist(indices_dir: str = str(INDICES_DIR)) -> bool:
        """Check if indices exist"""
        indices_path = Path(indices_dir)
        manifest_file = indices_path / "manifest.json"
        return manifest_file.exists()

    @staticmethod
    def clear_indices(indices_dir: str = str(INDICES_DIR)) -> bool:
        """Clear all saved indices"""
        try:
            indices_path = Path(indices_dir)
            if indices_path.exists():
                import shutil

                shutil.rmtree(indices_path)
                indices_path.mkdir(parents=True, exist_ok=True)
                logger.info(f"Cleared indices from {indices_dir}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error clearing indices: {e}")
            return False

    @staticmethod
    def get_indices_info(
        indices_dir: str = str(INDICES_DIR),
    ) -> Optional[List[Dict]]:
        """Get info about saved indices"""
        try:
            indices_path = Path(indices_dir)
            metadata_file = indices_path / "manifest.json"

            if not metadata_file.exists():
                return None

            with open(metadata_file, "r") as f:
                metadata = json.load(f)

            info = []
            for meta in metadata:
                info.append({
                    "index_id": meta["index_id"],
                    "num_chunks": meta["num_chunks"],
                })

            return info

        except Exception as e:
            logger.error(f"Error getting indices info: {e}")
            return None
