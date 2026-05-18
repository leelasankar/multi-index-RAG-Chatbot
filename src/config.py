"""Configuration module for RAG chatbot"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
INDICES_DIR = Path(os.getenv("INDICES_DIR", "./data/indices"))
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "./data/documents"))

INDICES_DIR.mkdir(parents=True, exist_ok=True)
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Groq (cloud, fast, free tier)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")
GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "llama3-8b-8192")

# Ollama (local fallback)
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:1b")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# FastAPI
API_PORT = int(os.getenv("API_PORT", 8000))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# RAG
NUM_INDICES = int(os.getenv("NUM_INDICES", 5))
TOP_K_PER_INDEX = int(os.getenv("TOP_K_PER_INDEX", 5))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.5))
CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", 1500))

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 400))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 30))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# nomic-embed-text produces 768-dim vectors
EMBEDDING_DIMENSION = 768
