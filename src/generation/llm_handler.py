"""LLM Handler — Groq cloud API (fast, free) with Ollama fallback"""

import logging
import os
import requests
import json
from typing import Optional, Iterator
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from src.config import OLLAMA_API_URL, OLLAMA_LLM_MODEL, GROQ_API_KEY, GROQ_LLM_MODEL

logger = logging.getLogger(__name__)

# Global session for connection pooling
_session = None

def get_session():
    global _session
    if _session is None:
        _session = requests.Session()
        retry_strategy = Retry(total=2, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=10)
        _session.mount("http://", adapter)
        _session.mount("https://", adapter)
    return _session


class GroqLLMHandler:
    """Ultra-fast cloud LLM via Groq (free tier: 14 400 req/day)"""

    def __init__(
        self,
        api_key: str = GROQ_API_KEY,
        model: str = GROQ_LLM_MODEL,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
    ):
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.api_url = "https://api.groq.com"

    def health_check(self) -> bool:
        try:
            self.client.models.list()
            return True
        except Exception as e:
            logger.error(f"Groq health check failed: {e}")
            return False

    def generate(self, prompt: str, stream: bool = False, max_tokens: int = 512) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=max_tokens,
                stream=False,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"Groq generate error: {e}")
            return f"Error: {e}"

    def stream_generate(self, prompt: str, max_tokens: int = 512) -> Iterator[str]:
        """Yield tokens one-by-one for SSE streaming"""
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in stream:
                token = chunk.choices[0].delta.content or ""
                if token:
                    yield token
        except Exception as e:
            logger.error(f"Groq stream error: {e}")
            yield f"Error: {e}"


class OllamaLLMHandler:
    """Fallback handler for local Ollama (used if no Groq key)"""

    def __init__(
        self,
        api_url: str = OLLAMA_API_URL,
        model: str = OLLAMA_LLM_MODEL,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
    ):
        self.api_url = api_url
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k

    def health_check(self) -> bool:
        try:
            response = get_session().get(f"{self.api_url}/api/tags", timeout=3)
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"Ollama health check failed: {e}")
            return False

    def generate(self, prompt: str, stream: bool = False, max_tokens: Optional[int] = None) -> str:
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                    "num_gpu": 0,
                },
            }
            if max_tokens:
                payload["options"]["num_predict"] = max_tokens
            r = get_session().post(f"{self.api_url}/api/generate", json=payload, timeout=120)
            if r.status_code != 200:
                logger.debug(f"Ollama error: {r.status_code}")
                return "Error generating response"
            return r.json().get("response", "")
        except Exception as e:
            logger.debug(f"Ollama error: {e}")
            return f"Error: {e}"

    def stream_generate(self, prompt: str, max_tokens: int = 512) -> Iterator[str]:
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": max_tokens,
                    "num_gpu": 0,
                },
            }
            r = get_session().post(f"{self.api_url}/api/generate", json=payload, stream=True, timeout=120)
            for line in r.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break
        except Exception as e:
            logger.debug(f"Stream error: {e}")


def get_llm_handler():
    """Return best available LLM handler: Groq if key set, else Ollama"""
    if GROQ_API_KEY and GROQ_API_KEY != "your_groq_api_key_here":
        logger.info("Using Groq LLM handler")
        return GroqLLMHandler()
    logger.info("Using Ollama LLM handler (local)")
    return OllamaLLMHandler()


class OllamaEmbeddings:
    """Legacy Ollama embeddings wrapper (kept for compatibility)"""

    def __init__(self, api_url: str = OLLAMA_API_URL, model: str = "nomic-embed-text"):
        self.api_url = api_url
        self.model = model

    def embed_text(self, text: str) -> list:
        try:
            r = get_session().post(
                f"{self.api_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=30,
            )
            if r.status_code != 200:
                return []
            return r.json().get("embedding", [])
        except Exception as e:
            logger.debug(f"Embedding error: {e}")
            return []
