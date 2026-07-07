"""Settings / connection test API routes."""

import redis

from fastapi import APIRouter, HTTPException
from openai import OpenAI

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("/test-redis")
def test_redis(redis_url: str = "redis://localhost:6379"):
    """Test Redis connection. Returns status and server info."""
    try:
        r = redis.from_url(redis_url, socket_connect_timeout=3)
        info = r.ping()
        return {"status": "ok", "message": "Redis connected.", "ping": info}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Redis connection failed: {str(e)}")


@router.get("/test-llm")
def test_llm(api_key: str, model: str = "deepseek-chat"):
    """Test DeepSeek API connection."""
    try:
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say 'ok' and nothing else."}],
            max_tokens=5,
        )
        return {"status": "ok", "message": f"DeepSeek connected. Model: {model}",
                "response": resp.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DeepSeek connection failed: {str(e)}")
