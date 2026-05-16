"""LLM Handler for Ollama integration"""

import requests
import json
import logging
from typing import Optional
from src.config import OLLAMA_API_URL, OLLAMA_LLM_MODEL, OLLAMA_EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class OllamaLLMHandler:
    """Handler for Ollama local LLM"""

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
        """Check if Ollama is running"""
        try:
            response = requests.get(f"{self.api_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False

    def generate(
        self,
        prompt: str,
        stream: bool = False,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate response using Ollama

        Args:
            prompt: The input prompt
            stream: Whether to stream response
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": stream,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
            }

            if max_tokens:
                payload["num_predict"] = max_tokens

            response = requests.post(
                f"{self.api_url}/api/generate",
                json=payload,
                timeout=60,
            )

            if response.status_code != 200:
                logger.error(f"Ollama API error: {response.status_code}")
                return "Error generating response"

            if stream:
                result = ""
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        result += data.get("response", "")
                return result
            else:
                data = response.json()
                return data.get("response", "")

        except Exception as e:
            logger.error(f"Error calling Ollama: {e}")
            return f"Error: {str(e)}"

    def chat(
        self,
        messages: list,
        stream: bool = False,
    ) -> str:
        """
        Chat endpoint with message history

        Args:
            messages: List of message dicts with 'role' and 'content'
            stream: Whether to stream response

        Returns:
            Generated chat response
        """
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": stream,
                "temperature": self.temperature,
            }

            response = requests.post(
                f"{self.api_url}/api/chat",
                json=payload,
                timeout=60,
            )

            if response.status_code != 200:
                logger.error(f"Ollama API error: {response.status_code}")
                return "Error generating response"

            if stream:
                result = ""
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        result += data.get("message", {}).get("content", "")
                return result
            else:
                data = response.json()
                return data.get("message", {}).get("content", "")

        except Exception as e:
            logger.error(f"Error calling Ollama chat: {e}")
            return f"Error: {str(e)}"


class OllamaEmbeddings:
    """Wrapper for Ollama embeddings"""

    def __init__(
        self,
        api_url: str = OLLAMA_API_URL,
        model: str = OLLAMA_EMBEDDING_MODEL,
    ):
        self.api_url = api_url
        self.model = model

    def embed_text(self, text: str) -> list:
        """Generate embedding for a single text"""
        try:
            response = requests.post(
                f"{self.api_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=60,
            )

            if response.status_code != 200:
                logger.error(f"Ollama embeddings error: {response.status_code}")
                return []

            data = response.json()
            return data.get("embedding", [])

        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return []

    def embed_texts(self, texts: list) -> list:
        """Generate embeddings for multiple texts"""
        embeddings = []
        for text in texts:
            embedding = self.embed_text(text)
            embeddings.append(embedding)
        return embeddings
