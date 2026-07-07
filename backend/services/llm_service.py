"""LLM service - DeepSeek API calls and SemanticCache integration."""

import json
import os
import time
from typing import Any
from urllib import request

from openai import OpenAI

# SemanticCache is imported lazily to avoid errors when sentence-transformers is not installed
_semantic_cache_instance: Any = None
_redis_url_cache: str = ""

# Ollama embedding config
OLLAMA_EMBED_URL = os.environ.get("OLLAMA_EMBED_URL", "http://localhost:11435/api/embed")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
# nomic-embed-text produces 768-dim vectors
OLLAMA_EMBED_DIMS = 768


def _ollama_embed(text: str) -> list[float]:
    """Call Ollama embedding API. Returns a 768-dim vector."""
    data = json.dumps({"model": OLLAMA_EMBED_MODEL, "input": text}).encode()
    req = request.Request(OLLAMA_EMBED_URL, data=data, headers={"Content-Type": "application/json"})
    # Bypass system proxy for localhost
    opener = request.build_opener(request.ProxyHandler({}))
    with opener.open(req, timeout=30) as resp:
        body = json.loads(resp.read())
    return body["embeddings"][0]


def _create_ollama_vectorizer():
    """Create a vectorizer backed by local Ollama nomic-embed-text (real semantic embeddings)."""
    from redisvl.utils.vectorize.base import BaseVectorizer

    class _OllamaVectorizer(BaseVectorizer):
        """Vectorizer using Ollama nomic-embed-text for real semantic embeddings."""

        def __init__(self, **kwargs):
            kwargs.setdefault("model", OLLAMA_EMBED_MODEL)
            kwargs.setdefault("dims", OLLAMA_EMBED_DIMS)
            kwargs.setdefault("dtype", "float32")
            super().__init__(**kwargs)

        def _embed(self, content: str = "", text: str = "", **kwargs) -> list[float]:
            content = content or text
            if not content:
                raise ValueError("No content provided")
            return _ollama_embed(content)

        def _embed_many(self, texts: list[str], **kwargs) -> list[list[float]]:
            return [_ollama_embed(t) for t in texts]

    return _OllamaVectorizer()


def _get_semantic_cache(redis_url: str) -> Any:
    """Get or create the persistent SemanticCache instance."""
    global _semantic_cache_instance, _redis_url_cache
    if _semantic_cache_instance is None or _redis_url_cache != redis_url:
        from redisvl.extensions.cache.llm import SemanticCache
        _semantic_cache_instance = SemanticCache(
            name="demo-semantic-cache",
            distance_threshold=0.28,
            vectorizer=_create_ollama_vectorizer(),
            redis_url=redis_url,
            overwrite=True,
        )
        _redis_url_cache = redis_url
    return _semantic_cache_instance


class LLMService:
    """Handles DeepSeek LLM calls and SemanticCache operations."""

    _api_key: str = ""
    _model: str = "deepseek-chat"
    _client: OpenAI | None = None

    @classmethod
    def set_api_key(cls, key: str) -> None:
        cls._api_key = key
        cls._client = None  # Reset client so it gets recreated

    @classmethod
    def set_model(cls, model: str) -> None:
        cls._model = model

    @classmethod
    def _get_client(cls) -> OpenAI:
        if cls._client is None:
            cls._client = OpenAI(
                api_key=cls._api_key,
                base_url="https://api.deepseek.com",
            )
        return cls._client

    @classmethod
    def direct_llm_call(cls, prompt: str, settings: dict | None = None) -> dict:
        """Call DeepSeek API directly. Returns {response, latency_ms, model}."""
        settings = settings or {}
        api_key = settings.get("api_key") or cls._api_key
        model = settings.get("model") or cls._model

        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.7,
        )
        elapsed = time.perf_counter() - start

        return {
            "response": resp.choices[0].message.content or "",
            "latency_ms": round(elapsed * 1000, 1),
            "model": model,
        }

    @classmethod
    def semantic_cache_check(cls, redis_url: str, prompt: str) -> dict | None:
        """Check SemanticCache for a matching prompt. Returns cache hit or None."""
        cache = _get_semantic_cache(redis_url)
        results = cache.check(prompt=prompt, num_results=1)
        if results:
            r = results[0]
            return {
                "prompt": r.get("prompt", ""),
                "response": r.get("response", ""),
                "hit": True,
                "distance": r.get("vector_distance", 0),
            }
        return None

    @classmethod
    def semantic_cache_store(cls, redis_url: str, prompt: str, response: str) -> str:
        """Store a prompt-response pair in SemanticCache."""
        cache = _get_semantic_cache(redis_url)
        key = cache.store(prompt=prompt, response=response)
        return key

    @classmethod
    def semantic_cache_clear(cls, redis_url: str) -> dict:
        """Clear the semantic cache."""
        global _semantic_cache_instance
        if _semantic_cache_instance is not None:
            _semantic_cache_instance.clear()
        return {"status": "cleared"}

    @classmethod
    def cached_llm_call(cls, prompt: str, redis_url: str, settings: dict | None = None) -> dict:
        """LLM call with semantic caching: check cache first, call LLM if miss, then store.

        Returns {response, latency_ms, hit, model, key}.
        """
        settings = settings or {}

        cache_start = time.perf_counter()
        cached = cls.semantic_cache_check(redis_url, prompt)
        cache_check_ms = round((time.perf_counter() - cache_start) * 1000, 1)

        if cached:
            return {
                "response": cached["response"],
                "latency_ms": cache_check_ms,
                "hit": True,
                "model": settings.get("model", cls._model),
                "key": "",
                "method": "semantic_cache",
            }

        # Cache miss — call DeepSeek
        llm_result = cls.direct_llm_call(prompt, settings)

        # Store in cache for next time
        try:
            cls.semantic_cache_store(redis_url, prompt, llm_result["response"])
        except Exception:
            pass

        return {
            "response": llm_result["response"],
            "latency_ms": llm_result["latency_ms"] + cache_check_ms,
            "hit": False,
            "model": llm_result["model"],
            "key": "",
            "method": "semantic_cache",
        }
