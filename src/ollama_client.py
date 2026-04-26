"""
Ollama client wrapper using pure httpx.
No external 'ollama' PyPI package required.
"""

import logging
import time
from typing import Optional, List, Union, Dict, Any
from dataclasses import dataclass
import httpx

logger = logging.getLogger(__name__)

@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    timeout: float = 120.0
    embedding_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2:latest"

class OllamaClient:
    def __init__(self, config: Optional[OllamaConfig] = None):
        self.config = config or OllamaConfig()
        self.http = httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=self.config.timeout,
        )

    async def close(self):
        await self.http.aclose()

    async def create_embeddings(
        self,
        input: Union[str, List[str]],
        model: Optional[str] = None,
        encoding_format: str = "float",
        options: Optional[dict] = None,
    ) -> dict:
        model = model or self.config.embedding_model
        inputs = input if isinstance(input, list) else [input]
        start = time.time()

        # Ollama /api/embed supports batching
        resp = await self.http.post(
            "/api/embed",
            json={"model": model, "input": inputs, "options": options or {}},
        )
        resp.raise_for_status()
        data = resp.json()

        # Rough token estimate (~4 chars per token for English)
        prompt_tokens = max(1, sum(len(str(t)) for t in inputs) // 4)

        return {
            "object": "list",
            "data": [
                {"object": "embedding", "embedding": emb, "index": i}
                for i, emb in enumerate(data.get("embeddings", []))
            ],
            "model": model,
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
            "_ollama": {"duration_ms": int((time.time() - start) * 1000)},
        }

    async def create_chat_completion(
        self,
        messages: List[dict],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stream: bool = False,
        tools: Optional[List[dict]] = None,
        options: Optional[dict] = None,
    ) -> dict:
        model = model or self.config.chat_model
        ollama_options = {"temperature": temperature, "top_p": top_p}
        if max_tokens:
            ollama_options["num_predict"] = max_tokens
        if options:
            ollama_options.update(options)

        start = time.time()
        resp = await self.http.post(
            "/api/chat",
            json={
                "model": model,
                "messages": messages,
                "options": ollama_options,
                "tools": tools,
                "stream": False,
            },
        )
        resp.raise_for_status()
        data = resp.json()

        msg = data.get("message", {})
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        return {
            "id": f"ollama-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": msg.get("role", "assistant"),
                        "content": msg.get("content", ""),
                        "tool_calls": msg.get("tool_calls"),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "_ollama": {
                "total_duration": data.get("total_duration"),
                "load_duration": data.get("load_duration"),
            },
        }