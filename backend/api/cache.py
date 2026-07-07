"""Cache and LLM speed-comparison API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.llm_service import LLMService
from backend.services.redis_service import RedisService

router = APIRouter(prefix="/api/cache", tags=["cache"])


class CacheSettings(BaseModel):
    redis_url: str = "redis://localhost:6379"
    prompt: str
    api_key: str = ""
    model: str = "deepseek-chat"


@router.post("/llm-direct")
def llm_direct(settings: CacheSettings):
    """Direct DeepSeek call (no cache). Returns response + latency."""
    try:
        if not settings.api_key:
            raise HTTPException(status_code=400, detail="API key required.")
        llm_settings = {"api_key": settings.api_key, "model": settings.model}
        result = LLMService.direct_llm_call(settings.prompt, llm_settings)
        return {**result, "method": "direct"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/exact")
def exact_cache(settings: CacheSettings):
    """Exact-match cache call: check cache, call LLM if miss, store."""
    try:
        if not settings.api_key:
            raise HTTPException(status_code=400, detail="API key required.")

        # Check exact cache
        cached = RedisService.exact_cache_check(settings.redis_url, settings.prompt)
        if cached:
            return {
                "response": cached["response"],
                "latency_ms": 1.0,
                "hit": True,
                "model": settings.model,
                "method": "exact_cache",
            }

        # Cache miss — call DeepSeek
        llm_settings = {"api_key": settings.api_key, "model": settings.model}
        llm_result = LLMService.direct_llm_call(settings.prompt, llm_settings)

        # Store in exact cache
        RedisService.exact_cache_store(settings.redis_url, settings.prompt, llm_result["response"])

        return {
            "response": llm_result["response"],
            "latency_ms": llm_result["latency_ms"],
            "hit": False,
            "model": settings.model,
            "method": "exact_cache",
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/semantic")
def semantic_cache(settings: CacheSettings):
    """SemanticCache call: check cache, call LLM if miss, store."""
    try:
        if not settings.api_key:
            raise HTTPException(status_code=400, detail="API key required.")

        llm_settings = {"api_key": settings.api_key, "model": settings.model}
        result = LLMService.cached_llm_call(settings.prompt, settings.redis_url, llm_settings)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/clear")
def clear_cache(settings: CacheSettings):
    """Clear all caches."""
    exact = RedisService.exact_cache_clear(settings.redis_url)
    semantic = LLMService.semantic_cache_clear(settings.redis_url)
    return {"exact": exact, "semantic": semantic}
