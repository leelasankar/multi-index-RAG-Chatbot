"""Configuration module for RAG chatbot"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Directories
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
INDICES_DIR = Path(os.getenv("INDICES_DIR", "./data/indices"))
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "./data/documents"))

# Create directories if they don't exist
INDICES_DIR.mkdir(parents=True, exist_ok=True)
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Ollama Configuration
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama2")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# FastAPI Configuration
API_PORT = int(os.getenv("API_PORT", 8000))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# RAG Configuration
NUM_INDICES = int(os.getenv("NUM_INDICES", 5))
TOP_K_PER_INDEX = int(os.getenv("TOP_K_PER_INDEX", 5))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.6))
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", 2000))

# Chunking Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Embedding dimension (nomic-embed-text uses 768)
EMBEDDING_DIMENSION = 768
