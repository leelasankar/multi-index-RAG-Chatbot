"""Pydantic schemas for API requests and responses"""

from pydantic import BaseModel
from typing import List, Optional, Dict


class ChatRequest(BaseModel):
    """Chat request schema"""

    query: str
    top_k: Optional[int] = 5
    similarity_threshold: Optional[float] = 0.6


class SourceInfo(BaseModel):
    """Source information in response"""

    source: str
    chunk_id: int
    relevance: float


class ChatResponse(BaseModel):
    """Chat response schema"""

    response: str
    sources: List[SourceInfo]
    num_documents: int
    query: str


class HealthResponse(BaseModel):
    """Health check response"""

    status: str
    ollama_connected: bool
    indices_available: bool
    message: str


class IndexInfo(BaseModel):
    """Information about indices"""

    index_id: int
    num_chunks: int


class StatsResponse(BaseModel):
    """Statistics response"""

    num_indices: int
    total_chunks: int
    chunks_per_index: List[int]
    llm_model: str
    llm_temperature: float


class ErrorResponse(BaseModel):
    """Error response"""

    error: str
    details: Optional[str] = None
