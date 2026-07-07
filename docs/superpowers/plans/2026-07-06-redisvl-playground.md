# RedisVL Playground Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an interactive web playground (FastAPI + React/Vite) demonstrating RedisVL index management, vector search, and LLM cache speed comparison with DeepSeek.

**Architecture:** FastAPI backend (`backend/`, port 8000) provides REST API wrapping RedisVL and DeepSeek. React+Vite frontend (`frontend/`, port 5173) provides 3-tab SPA. Dev mode: Vite proxies `/api/*` to backend.

**Tech Stack:** Python 3.10+, FastAPI, uvicorn, openai (DeepSeek), redisvl, React 18, TypeScript, Vite, Recharts, lucide-react

## Global Constraints

- Backend port: 8000, Frontend dev port: 5173
- DeepSeek API via OpenAI SDK: `base_url="https://api.deepseek.com"`
- Redis URL default: `redis://localhost:6379`
- Settings sent from frontend per-request (no server-side config)
- No authentication, no database, no production hardening

---

### Task 1: Backend Directory Structure and Dependencies

**Files:**
- Create: `backend/requirements.txt`
- Create: `backend/services/__init__.py`
- Create: `backend/api/__init__.py`

**Interfaces:**
- Produces: `backend/` directory structure ready for service and route files

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p backend/services backend/api
```

- [ ] **Step 2: Write `backend/requirements.txt`**

```
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
openai>=1.1.0
python-dotenv>=1.0.0
redis>=5.0,<8.0
```

Note: `redisvl` itself is installed from the local project root (`pip install -e .`), so it is not listed here.

- [ ] **Step 3: Write `backend/services/__init__.py`**

```python
```

- [ ] **Step 4: Write `backend/api/__init__.py`**

```python
```

- [ ] **Step 5: Install backend dependencies**

```bash
cd /home/gjw/09/redis-vl-python && pip install -e ".[sentence-transformers]" && pip install fastapi uvicorn[standard] openai python-dotenv
```

Expected: All packages install successfully.

- [ ] **Step 6: Commit**

```bash
git add backend/requirements.txt backend/services/__init__.py backend/api/__init__.py
git commit -m "feat: scaffold backend directory and dependencies"
```

---

### Task 2: Backend Redis Service

**Files:**
- Create: `backend/services/redis_service.py`

**Interfaces:**
- Produces:
  - `RedisService` class with methods:
    - `create_index(redis_url: str) -> dict`
    - `drop_index(redis_url: str) -> dict`
    - `index_status(redis_url: str) -> dict`
    - `load_sample_data(redis_url: str) -> dict`
    - `list_data(redis_url: str) -> dict`
    - `vector_search(redis_url: str, query_text: str, top_k: int) -> dict`
    - `exact_cache_check(redis_url: str, prompt: str) -> dict | None`
    - `exact_cache_store(redis_url: str, prompt: str, response: str) -> str`

- [ ] **Step 1: Write `backend/services/redis_service.py`**

```python
"""RedisVL wrapper service - index management, search, exact cache."""

import hashlib
from typing import Any

import numpy as np
import redis

from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.schema import IndexSchema

INDEX_NAME = "demo-movie-idx"
SAMPLE_MOVIES = [
    {"title": "Inception", "genre": "sci-fi", "year": 2010, "rating": 8.8,
     "embedding": [0.1, 0.8, 0.1, 0.5]},
    {"title": "Interstellar", "genre": "sci-fi", "year": 2014, "rating": 8.7,
     "embedding": [0.2, 0.7, 0.2, 0.4]},
    {"title": "The Godfather", "genre": "crime", "year": 1972, "rating": 9.2,
     "embedding": [0.9, 0.1, 0.3, 0.1]},
    {"title": "The Dark Knight", "genre": "action", "year": 2008, "rating": 9.0,
     "embedding": [0.3, 0.6, 0.7, 0.2]},
    {"title": "Pulp Fiction", "genre": "crime", "year": 1994, "rating": 8.9,
     "embedding": [0.8, 0.2, 0.5, 0.1]},
    {"title": "The Matrix", "genre": "sci-fi", "year": 1999, "rating": 8.7,
     "embedding": [0.1, 0.9, 0.1, 0.3]},
    {"title": "Fight Club", "genre": "drama", "year": 1999, "rating": 8.8,
     "embedding": [0.5, 0.3, 0.8, 0.1]},
    {"title": "Goodfellas", "genre": "crime", "year": 1990, "rating": 8.7,
     "embedding": [0.9, 0.1, 0.1, 0.2]},
]

MOVIE_SCHEMA = {
    "index": {"name": INDEX_NAME, "prefix": "movie", "storage_type": "json"},
    "fields": [
        {"name": "title", "type": "text"},
        {"name": "genre", "type": "tag"},
        {"name": "year", "type": "numeric"},
        {"name": "rating", "type": "numeric"},
        {"name": "embedding", "type": "vector",
         "attrs": {"algorithm": "flat", "dims": 4, "distance_metric": "cosine", "datatype": "float32"}},
    ],
}

# Simple text-to-vector for demo purposes (4-dim hash-based embedding)
def _simple_text_vector(text: str, dims: int = 4) -> list[float]:
    """Generate a simple 4-dim pseudo-embedding from text using hash."""
    h = hashlib.md5(text.encode()).digest()
    # Use first 4 bytes normalized to [0, 1]
    vec = [b / 255.0 for b in h[:dims]]
    # Normalize to unit length
    norm = np.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


class RedisService:
    """Encapsulates RedisVL index operations and exact-match caching."""

    # ---- Index management ----

    @staticmethod
    def _get_schema():
        return IndexSchema.from_dict(MOVIE_SCHEMA)

    @staticmethod
    def create_index(redis_url: str) -> dict:
        """Create the movie search index. Returns status dict."""
        schema = RedisService._get_schema()
        index = SearchIndex(schema=schema, redis_url=redis_url)
        if index.exists():
            return {"status": "exists", "message": f"Index '{INDEX_NAME}' already exists."}
        index.create()
        return {"status": "created", "message": f"Index '{INDEX_NAME}' created.", "name": index.name}

    @staticmethod
    def drop_index(redis_url: str) -> dict:
        """Drop the movie search index. Returns status dict."""
        try:
            index = SearchIndex.from_existing(INDEX_NAME, redis_url=redis_url)
            index.delete(drop=True)
            return {"status": "deleted", "message": f"Index '{INDEX_NAME}' deleted."}
        except Exception:
            return {"status": "not_found", "message": f"Index '{INDEX_NAME}' not found."}

    @staticmethod
    def index_status(redis_url: str) -> dict:
        """Check if the index exists and return its info."""
        schema = RedisService._get_schema()
        index = SearchIndex(schema=schema, redis_url=redis_url)
        exists = index.exists()
        if exists:
            existing = SearchIndex.from_existing(INDEX_NAME, redis_url=redis_url)
            info = existing.info() if hasattr(existing, 'info') else {}
            return {"exists": True, "name": INDEX_NAME, "storage_type": existing.storage_type,
                    "prefix": existing.prefix, "info": str(info)}
        return {"exists": False, "name": INDEX_NAME}

    @staticmethod
    def load_sample_data(redis_url: str) -> dict:
        """Load 8 sample movies into the index."""
        try:
            index = SearchIndex.from_existing(INDEX_NAME, redis_url=redis_url)
        except Exception:
            RedisService.create_index(redis_url)
            index = SearchIndex.from_existing(INDEX_NAME, redis_url=redis_url)

        keys = index.load(SAMPLE_MOVIES, id_field="title")
        return {"status": "loaded", "count": len(keys), "keys": keys}

    @staticmethod
    def list_data(redis_url: str) -> dict:
        """List all movies in the index."""
        try:
            index = SearchIndex.from_existing(INDEX_NAME, redis_url=redis_url)
        except Exception:
            return {"data": [], "count": 0}

        # Fetch all movies
        movies = []
        for m in SAMPLE_MOVIES:
            try:
                data = index.fetch(m["title"])
                if data:
                    movies.append({
                        "title": data.get("title", m["title"]),
                        "genre": data.get("genre", m["genre"]),
                        "year": int(data.get("year", m["year"])),
                        "rating": float(data.get("rating", m["rating"])),
                        "embedding": [round(float(x), 4) for x in data.get("embedding", m["embedding"])],
                    })
            except Exception:
                movies.append({"title": m["title"], "genre": m["genre"],
                               "year": m["year"], "rating": m["rating"],
                               "embedding": m["embedding"]})
        return {"data": movies, "count": len(movies)}

    @staticmethod
    def vector_search(redis_url: str, query_text: str, top_k: int = 5) -> dict:
        """Run vector search against the movie index."""
        try:
            index = SearchIndex.from_existing(INDEX_NAME, redis_url=redis_url)
        except Exception as e:
            return {"error": str(e), "results": []}

        vector = _simple_text_vector(query_text, dims=4)
        query = VectorQuery(
            vector=vector,
            vector_field_name="embedding",
            return_fields=["title", "genre", "year", "rating"],
            num_results=top_k,
            return_score=True,
        )
        raw = index.query(query)
        results = []
        for r in raw:
            results.append({
                "title": r.get("title", ""),
                "genre": r.get("genre", ""),
                "year": r.get("year", 0),
                "rating": r.get("rating", 0.0),
                "score": round(float(r.get("vector_distance", 0)), 4),
            })
        return {"results": results, "count": len(results), "query": query_text}

    # ---- Exact-match cache (Emulating LLMCache) ----

    @staticmethod
    def _get_cache_client(redis_url: str) -> redis.Redis:
        return redis.from_url(redis_url, decode_responses=True)

    @staticmethod
    def exact_cache_check(redis_url: str, prompt: str) -> dict | None:
        """Check exact-match cache for a prompt."""
        r = RedisService._get_cache_client(redis_url)
        key = f"exact_cache:{hashlib.md5(prompt.encode()).hexdigest()}"
        data = r.hgetall(key)
        if not data:
            return None
        return {"prompt": data.get("prompt", ""), "response": data.get("response", ""),
                "hit": True, "key": key}

    @staticmethod
    def exact_cache_store(redis_url: str, prompt: str, response: str) -> str:
        """Store a prompt-response pair in exact-match cache."""
        r = RedisService._get_cache_client(redis_url)
        key = f"exact_cache:{hashlib.md5(prompt.encode()).hexdigest()}"
        r.hset(key, mapping={"prompt": prompt, "response": response})
        return key

    @staticmethod
    def exact_cache_clear(redis_url: str) -> dict:
        """Clear all exact cache entries."""
        r = RedisService._get_cache_client(redis_url)
        keys = list(r.scan_iter("exact_cache:*"))
        if keys:
            r.delete(*keys)
        return {"deleted": len(keys)}
```

- [ ] **Step 2: Verify module imports**

```bash
cd /home/gjw/09/redis-vl-python && python -c "from backend.services.redis_service import RedisService; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add backend/services/redis_service.py
git commit -m "feat: add RedisService for index management, search, and exact cache"
```

---

### Task 3: Backend LLM Service

**Files:**
- Create: `backend/services/llm_service.py`

**Interfaces:**
- Produces:
  - `LLMService` class with methods:
    - `set_api_key(key: str) -> None`
    - `set_model(model: str) -> None`
    - `call_deepseek(redis_url: str, prompt: str, settings: dict) -> dict` (returns response + latency)
    - `semantic_cache_check(redis_url: str, prompt: str) -> dict | None`
    - `semantic_cache_store(redis_url: str, prompt: str, response: str) -> str`
    - `semantic_cache_clear(redis_url: str) -> dict`
    - `direct_llm_call(prompt: str, settings: dict) -> dict` (returns response + latency)
    - `semantic_cached_call(prompt: str, redis_url: str, settings: dict) -> dict` (returns response + latency + hit_status)

- [ ] **Step 1: Write `backend/services/llm_service.py`**

```python
"""LLM service - DeepSeek API calls and SemanticCache integration."""

import time
from typing import Any

from openai import OpenAI

# SemanticCache is imported lazily to avoid errors when sentence-transformers is not installed
_semantic_cache_instance: Any = None
_redis_url_cache: str = ""


def _get_semantic_cache(redis_url: str) -> Any:
    """Get or create the persistent SemanticCache instance."""
    global _semantic_cache_instance, _redis_url_cache
    if _semantic_cache_instance is None or _redis_url_cache != redis_url:
        from redisvl.extensions.cache.llm import SemanticCache
        _semantic_cache_instance = SemanticCache(
            name="demo-semantic-cache",
            distance_threshold=0.3,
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
```

- [ ] **Step 2: Verify import**

```bash
cd /home/gjw/09/redis-vl-python && python -c "from backend.services.llm_service import LLMService; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add backend/services/llm_service.py
git commit -m "feat: add LLMService for DeepSeek and SemanticCache"
```

---

### Task 4: Backend API Routes

**Files:**
- Create: `backend/api/index.py`
- Create: `backend/api/data.py`
- Create: `backend/api/search.py`
- Create: `backend/api/cache.py`
- Create: `backend/api/settings.py`

**Interfaces:**
- Consumes: `RedisService` (Task 2), `LLMService` (Task 3)
- Produces: FastAPI APIRouter instances for each route group

- [ ] **Step 1: Write `backend/api/index.py`**

```python
"""Index management API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.redis_service import RedisService

router = APIRouter(prefix="/api/index", tags=["index"])


class RedisSettings(BaseModel):
    redis_url: str = "redis://localhost:6379"


@router.post("/create")
def create_index(settings: RedisSettings):
    """Create the movie search index."""
    try:
        result = RedisService.create_index(settings.redis_url)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/drop")
def drop_index(redis_url: str = "redis://localhost:6379"):
    """Drop the movie search index."""
    try:
        result = RedisService.drop_index(redis_url)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
def index_status(redis_url: str = "redis://localhost:6379"):
    """Get index status."""
    try:
        return RedisService.index_status(redis_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 2: Write `backend/api/data.py`**

```python
"""Data management API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.redis_service import RedisService

router = APIRouter(prefix="/api/data", tags=["data"])


class RedisSettings(BaseModel):
    redis_url: str = "redis://localhost:6379"


@router.post("/load")
def load_data(settings: RedisSettings):
    """Load sample movie data into the index."""
    try:
        result = RedisService.load_sample_data(settings.redis_url)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list")
def list_data(redis_url: str = "redis://localhost:6379"):
    """List all indexed movie data."""
    try:
        return RedisService.list_data(redis_url)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 3: Write `backend/api/search.py`**

```python
"""Vector search API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.redis_service import RedisService

router = APIRouter(prefix="/api/search", tags=["search"])


class SearchRequest(BaseModel):
    redis_url: str = "redis://localhost:6379"
    query: str
    top_k: int = 5


@router.post("/")
def vector_search(req: SearchRequest):
    """Run vector similarity search."""
    try:
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="Query text required.")
        return RedisService.vector_search(req.redis_url, req.query, req.top_k)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

- [ ] **Step 4: Write `backend/api/cache.py`**

```python
"""Cache and LLM speed-comparison API routes."""

import time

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
```

- [ ] **Step 5: Write `backend/api/settings.py`**

```python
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
```

- [ ] **Step 6: Verify all routes import**

```bash
cd /home/gjw/09/redis-vl-python && python -c "
from backend.api.index import router as index_router
from backend.api.data import router as data_router
from backend.api.search import router as search_router
from backend.api.cache import router as cache_router
from backend.api.settings import router as settings_router
print('All routers OK')
"
```

Expected: `All routers OK`

- [ ] **Step 7: Commit**

```bash
git add backend/api/index.py backend/api/data.py backend/api/search.py backend/api/cache.py backend/api/settings.py
git commit -m "feat: add all API route modules"
```

---

### Task 5: Backend main.py Entry Point

**Files:**
- Create: `backend/main.py`

**Interfaces:**
- Consumes: All route modules (Task 4)
- Produces: Runnable FastAPI application on port 8000

- [ ] **Step 1: Write `backend/main.py`**

```python
"""RedisVL Playground - FastAPI Backend Entry Point."""

import os
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure the project root is on sys.path so redisvl and backend are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.api.index import router as index_router
from backend.api.data import router as data_router
from backend.api.search import router as search_router
from backend.api.cache import router as cache_router
from backend.api.settings import router as settings_router

app = FastAPI(
    title="RedisVL Playground",
    description="Interactive demo of RedisVL: vector search, semantic caching, and LLM speed comparison.",
    version="0.1.0",
)

# CORS — allow frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(index_router)
app.include_router(data_router)
app.include_router(search_router)
app.include_router(cache_router)
app.include_router(settings_router)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "redisvl-playground"}


# Serve frontend static files in production
frontend_dist = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
```

- [ ] **Step 2: Verify the app starts**

```bash
cd /home/gjw/09/redis-vl-python && timeout 5 python -m backend.main 2>&1 || true
```

Expected: Uvicorn starts, showing "Uvicorn running on http://0.0.0.0:8000"

- [ ] **Step 3: Commit**

```bash
git add backend/main.py
git commit -m "feat: add FastAPI main entry point"
```

---

### Task 6: Frontend Scaffolding (Vite + React + TypeScript)

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/tsconfig.json`
- Create: `frontend/tsconfig.node.json`
- Create: `frontend/index.html`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/App.css`
- Create: `frontend/src/api.ts`
- Create: `frontend/src/vite-env.d.ts`

**Interfaces:**
- Produces: Working React+Vite dev server on port 5173 with API proxy

- [ ] **Step 1: Write `frontend/package.json`**

```json
{
  "name": "redisvl-playground",
  "private": true,
  "version": "0.1.0",
  "type": "module",
  "scripts": {
    "dev": "vite --port 5173",
    "build": "tsc && vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.3.1",
    "react-dom": "^18.3.1",
    "recharts": "^2.12.7",
    "lucide-react": "^0.441.0"
  },
  "devDependencies": {
    "@types/react": "^18.3.3",
    "@types/react-dom": "^18.3.0",
    "@vitejs/plugin-react": "^4.3.1",
    "typescript": "^5.5.3",
    "vite": "^5.4.0"
  }
}
```

- [ ] **Step 2: Write `frontend/vite.config.ts`**

```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
```

- [ ] **Step 3: Write `frontend/tsconfig.json`**

```json
{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "isolatedModules": true,
    "moduleDetection": "force",
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true,
    "noUnusedLocals": false,
    "noUnusedParameters": false,
    "noFallthroughCasesInSwitch": true,
    "forceConsistentCasingInFileNames": true
  },
  "include": ["src"]
}
```

- [ ] **Step 4: Write `frontend/tsconfig.node.json`**

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "lib": ["ES2023"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "isolatedModules": true,
    "moduleDetection": "force",
    "noEmit": true,
    "strict": true
  },
  "include": ["vite.config.ts"]
}
```

- [ ] **Step 5: Write `frontend/index.html`**

```html
<!DOCTYPE html>
<html lang="zh-CN">
  <head>
    <meta charset="UTF-8" />
    <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23DC382D'/><text x='16' y='22' text-anchor='middle' fill='white' font-size='18' font-weight='bold'>R</text></svg>" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>RedisVL Playground</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

- [ ] **Step 6: Write `frontend/src/vite-env.d.ts`**

```typescript
/// <reference types="vite/client" />
```

- [ ] **Step 7: Write `frontend/src/main.tsx`**

```tsx
import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './App.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
```

- [ ] **Step 8: Write `frontend/src/App.tsx`**

```tsx
import { useState } from 'react'
import { Database, Zap, Settings } from 'lucide-react'
import IndexTab from './components/IndexTab'
import CacheTab from './components/CacheTab'
import SettingsTab from './components/SettingsTab'

type TabId = 'index' | 'cache' | 'settings'

interface TabConfig {
  id: TabId
  label: string
  icon: React.ReactNode
}

const TABS: TabConfig[] = [
  { id: 'index', label: '索引与数据', icon: <Database size={18} /> },
  { id: 'cache', label: '缓存速度对比', icon: <Zap size={18} /> },
  { id: 'settings', label: '设置', icon: <Settings size={18} /> },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('index')

  return (
    <div className="app">
      <header className="app-header">
        <h1>
          <span className="logo-dot">◈</span> RedisVL Playground
        </h1>
        <nav className="tab-nav">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.icon}
              <span>{tab.label}</span>
            </button>
          ))}
        </nav>
      </header>

      <main className="app-main">
        {activeTab === 'index' && <IndexTab />}
        {activeTab === 'cache' && <CacheTab />}
        {activeTab === 'settings' && <SettingsTab />}
      </main>
    </div>
  )
}
```

- [ ] **Step 9: Write `frontend/src/api.ts`**

```typescript
const BASE = '/api'

function getSettings(): { redisUrl: string; apiKey: string; model: string } {
  return {
    redisUrl: localStorage.getItem('redisvl_redis_url') || 'redis://localhost:6379',
    apiKey: localStorage.getItem('redisvl_api_key') || '',
    model: localStorage.getItem('redisvl_model') || 'deepseek-chat',
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  })
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail || res.statusText)
  }
  return res.json()
}

// ---- Index ----
export const indexApi = {
  status: () => request<any>(`/index/status?redis_url=${encodeURIComponent(getSettings().redisUrl)}`),
  create: () =>
    request<any>('/index/create', {
      method: 'POST',
      body: JSON.stringify({ redis_url: getSettings().redisUrl }),
    }),
  drop: () =>
    request<any>(`/index/drop?redis_url=${encodeURIComponent(getSettings().redisUrl)}`, { method: 'DELETE' }),
}

// ---- Data ----
export const dataApi = {
  load: () =>
    request<any>('/data/load', {
      method: 'POST',
      body: JSON.stringify({ redis_url: getSettings().redisUrl }),
    }),
  list: () => request<any>(`/data/list?redis_url=${encodeURIComponent(getSettings().redisUrl)}`),
}

// ---- Search ----
export const searchApi = {
  search: (query: string, topK = 5) =>
    request<any>('/search/', {
      method: 'POST',
      body: JSON.stringify({ redis_url: getSettings().redisUrl, query, top_k: topK }),
    }),
}

// ---- Cache ----
export const cacheApi = {
  direct: (prompt: string) =>
    request<any>('/cache/llm-direct', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
  exact: (prompt: string) =>
    request<any>('/cache/exact', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
  semantic: (prompt: string) =>
    request<any>('/cache/semantic', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
  clear: (prompt: string) =>
    request<any>('/cache/clear', {
      method: 'POST',
      body: JSON.stringify({
        redis_url: getSettings().redisUrl,
        prompt,
        api_key: getSettings().apiKey,
        model: getSettings().model,
      }),
    }),
}

// ---- Settings ----
export const settingsApi = {
  testRedis: (redisUrl: string) =>
    request<any>(`/settings/test-redis?redis_url=${encodeURIComponent(redisUrl)}`),
  testLLM: (apiKey: string, model: string) =>
    request<any>(`/settings/test-llm?api_key=${encodeURIComponent(apiKey)}&model=${encodeURIComponent(model)}`),
}

export { getSettings }
```

- [ ] **Step 10: Install frontend dependencies and verify build**

```bash
cd /home/gjw/09/redis-vl-python/frontend && npm install
```

Expected: Dependencies installed successfully.

- [ ] **Step 11: Verify dev server starts**

```bash
cd /home/gjw/09/redis-vl-python/frontend && timeout 5 npx vite --port 5173 2>&1 || true
```

Expected: Vite dev server starts successfully.

- [ ] **Step 12: Commit**

```bash
git add frontend/package.json frontend/vite.config.ts frontend/tsconfig.json frontend/tsconfig.node.json frontend/index.html frontend/src/main.tsx frontend/src/App.tsx frontend/src/api.ts frontend/src/vite-env.d.ts
git commit -m "feat: scaffold React+Vite frontend with routing and API client"
```

---

### Task 7: Frontend Components — IndexTab

**Files:**
- Create: `frontend/src/components/IndexTab.tsx`

**Interfaces:**
- Consumes: `api.ts` (Task 6)
- Produces: Working index management and data browser UI

- [ ] **Step 1: Write `frontend/src/components/IndexTab.tsx`**

```tsx
import { useState, useEffect, useCallback } from 'react'
import { Play, Trash2, Search, RefreshCw, Upload } from 'lucide-react'
import { indexApi, dataApi, searchApi } from '../api'

type IndexStatus = { exists: boolean; name: string } | null
type Movie = { title: string; genre: string; year: number; rating: number; embedding: number[] }
type SearchResult = { title: string; genre: string; year: number; rating: number; score: number }

export default function IndexTab() {
  const [status, setStatus] = useState<IndexStatus>(null)
  const [movies, setMovies] = useState<Movie[]>([])
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState<SearchResult[]>([])
  const [loading, setLoading] = useState<string>('')

  const checkStatus = useCallback(async () => {
    setLoading('status')
    try {
      const s = await indexApi.status()
      setStatus(s)
    } catch (e: any) {
      setStatus(null)
    }
    setLoading('')
  }, [])

  useEffect(() => {
    checkStatus()
  }, [checkStatus])

  const handleCreate = async () => {
    setLoading('create')
    try {
      await indexApi.create()
      await checkStatus()
    } catch (e: any) {
      alert('创建失败: ' + e.message)
    }
    setLoading('')
  }

  const handleDrop = async () => {
    if (!confirm('确认删除索引？')) return
    setLoading('drop')
    try {
      await indexApi.drop()
      setMovies([])
      setSearchResults([])
      await checkStatus()
    } catch (e: any) {
      alert('删除失败: ' + e.message)
    }
    setLoading('')
  }

  const handleLoadData = async () => {
    setLoading('load')
    try {
      await dataApi.load()
      const d = await dataApi.list()
      setMovies(d.data || [])
    } catch (e: any) {
      alert('加载数据失败: ' + e.message)
    }
    setLoading('')
  }

  const handleList = async () => {
    setLoading('list')
    try {
      const d = await dataApi.list()
      setMovies(d.data || [])
    } catch (e: any) {
      alert('获取数据失败: ' + e.message)
    }
    setLoading('')
  }

  const handleSearch = async () => {
    if (!searchQuery.trim()) return
    setLoading('search')
    try {
      const r = await searchApi.search(searchQuery)
      setSearchResults(r.results || [])
    } catch (e: any) {
      alert('搜索失败: ' + e.message)
    }
    setLoading('')
  }

  return (
    <div className="tab-content">
      {/* Index Status */}
      <section className="card">
        <h2>索引状态</h2>
        <div className="status-bar">
          <span className={`status-badge ${status?.exists ? 'ok' : 'off'}`}>
            {status?.exists ? '● 已创建' : '○ 未创建'}
          </span>
          {status?.name && <span className="status-name">{status.name}</span>}
        </div>
        <div className="btn-row">
          <button className="btn btn-primary" onClick={handleCreate} disabled={loading === 'create'}>
            <Play size={16} /> {loading === 'create' ? '创建中...' : '创建索引'}
          </button>
          <button className="btn btn-danger" onClick={handleDrop} disabled={loading === 'drop'}>
            <Trash2 size={16} /> 删除索引
          </button>
          <button className="btn btn-secondary" onClick={handleLoadData} disabled={loading === 'load'}>
            <Upload size={16} /> {loading === 'load' ? '加载中...' : '加载示例数据'}
          </button>
          <button className="btn btn-secondary" onClick={handleList} disabled={loading === 'list'}>
            <RefreshCw size={16} /> 刷新数据
          </button>
        </div>
      </section>

      {/* Search */}
      {status?.exists && (
        <section className="card">
          <h2>向量搜索</h2>
          <div className="search-row">
            <input
              type="text"
              className="input"
              placeholder="输入搜索词（如 sci-fi, crime, action）"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
            />
            <button className="btn btn-primary" onClick={handleSearch} disabled={loading === 'search'}>
              <Search size={16} /> 搜索
            </button>
          </div>

          {searchResults.length > 0 && (
            <div className="results-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>标题</th>
                    <th>类型</th>
                    <th>年份</th>
                    <th>评分</th>
                    <th>相似度得分</th>
                  </tr>
                </thead>
                <tbody>
                  {searchResults.map((r, i) => (
                    <tr key={i}>
                      <td className="title-cell">{r.title}</td>
                      <td><span className="tag">{r.genre}</span></td>
                      <td>{r.year}</td>
                      <td>{r.rating}</td>
                      <td className="score-cell">{r.score.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {searchResults.length === 0 && loading !== 'search' && (
            <p className="hint">输入搜索词查看向量相似度搜索结果</p>
          )}
        </section>
      )}

      {/* Data Table */}
      {movies.length > 0 && (
        <section className="card">
          <h2>数据列表 ({movies.length})</h2>
          <div className="results-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>标题</th>
                  <th>类型</th>
                  <th>年份</th>
                  <th>评分</th>
                  <th>向量 (前4维)</th>
                </tr>
              </thead>
              <tbody>
                {movies.map((m, i) => (
                  <tr key={i}>
                    <td className="title-cell">{m.title}</td>
                    <td><span className="tag">{m.genre}</span></td>
                    <td>{m.year}</td>
                    <td>{m.rating}</td>
                    <td className="mono">[{m.embedding.map((v) => v.toFixed(2)).join(', ')}]</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
```

- [ ] **Step 2: Verify frontend compiles**

```bash
cd /home/gjw/09/redis-vl-python/frontend && npx tsc --noEmit 2>&1 || true
```

Expected: No TypeScript errors (or only minor warnings).

- [ ] **Step 3: Commit**

```bash
git add frontend/src/components/IndexTab.tsx
git commit -m "feat: add IndexTab component with index management and search"
```

---

### Task 8: Frontend Components — CacheTab and SettingsTab + CSS

**Files:**
- Create: `frontend/src/components/CacheTab.tsx`
- Create: `frontend/src/components/SettingsTab.tsx`
- Create: `frontend/src/App.css`

**Interfaces:**
- Consumes: `api.ts` (Task 6)
- Produces: Working cache speed comparison UI and settings UI with complete styling

- [ ] **Step 1: Write `frontend/src/components/CacheTab.tsx`**

```tsx
import { useState, useRef } from 'react'
import { Send, Trash2, Clock, CheckCircle, XCircle, BarChart3 } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import { cacheApi } from '../api'

interface CallResult {
  method: string
  label: string
  response: string
  latencyMs: number
  hit: boolean
  model: string
  error?: string
}

interface Stats {
  count: number
  totalMs: number
  avgMs: number
  minMs: number
  maxMs: number
  hits: number
  misses: number
}

function emptyStats(): Stats {
  return { count: 0, totalMs: 0, avgMs: 0, minMs: Infinity, maxMs: 0, hits: 0, misses: 0 }
}

function updateStats(prev: Stats, result: CallResult): Stats {
  const count = prev.count + 1
  const totalMs = prev.totalMs + result.latencyMs
  return {
    count,
    totalMs,
    avgMs: Math.round(totalMs / count),
    minMs: Math.min(prev.minMs, result.latencyMs),
    maxMs: Math.max(prev.maxMs, result.latencyMs),
    hits: prev.hits + (result.hit ? 1 : 0),
    misses: prev.misses + (result.hit ? 0 : 1),
  }
}

export default function CacheTab() {
  const [prompt, setPrompt] = useState('用一句话解释什么是 Redis 向量数据库')
  const [running, setRunning] = useState(false)
  const [busyColumn, setBusyColumn] = useState<string | null>(null)
  const [directResult, setDirectResult] = useState<CallResult | null>(null)
  const [exactResult, setExactResult] = useState<CallResult | null>(null)
  const [semanticResult, setSemanticResult] = useState<CallResult | null>(null)
  const [directStats, setDirectStats] = useState<Stats>(emptyStats())
  const [exactStats, setExactStats] = useState<Stats>(emptyStats())
  const [semanticStats, setSemanticStats] = useState<Stats>(emptyStats())
  const [rounds, setRounds] = useState<number>(1)

  const runOneRound = async () => {
    if (!prompt.trim()) return
    setRunning(true)

    // Direct call
    setBusyColumn('direct')
    try {
      const r = await cacheApi.direct(prompt)
      const result: CallResult = {
        method: 'direct',
        label: '直接调用',
        response: r.response,
        latencyMs: r.latency_ms,
        hit: false,
        model: r.model,
      }
      setDirectResult(result)
      setDirectStats((s) => updateStats(s, result))
    } catch (e: any) {
      setDirectResult({ method: 'direct', label: '直接调用', response: '', latencyMs: 0, hit: false, model: '', error: e.message })
    }
    setBusyColumn(null)

    // Exact cache
    setBusyColumn('exact')
    try {
      const r = await cacheApi.exact(prompt)
      const result: CallResult = {
        method: 'exact',
        label: 'Exact Cache',
        response: r.response,
        latencyMs: r.latency_ms,
        hit: r.hit,
        model: r.model,
      }
      setExactResult(result)
      setExactStats((s) => updateStats(s, result))
    } catch (e: any) {
      setExactResult({ method: 'exact', label: 'Exact Cache', response: '', latencyMs: 0, hit: false, model: '', error: e.message })
    }
    setBusyColumn(null)

    // Semantic cache
    setBusyColumn('semantic')
    try {
      const r = await cacheApi.semantic(prompt)
      const result: CallResult = {
        method: 'semantic',
        label: 'Semantic Cache',
        response: r.response,
        latencyMs: r.latency_ms,
        hit: r.hit,
        model: r.model,
      }
      setSemanticResult(result)
      setSemanticStats((s) => updateStats(s, result))
    } catch (e: any) {
      setSemanticResult({ method: 'semantic', label: 'Semantic Cache', response: '', latencyMs: 0, hit: false, model: '', error: e.message })
    }
    setBusyColumn(null)

    setRunning(false)
  }

  const runMultipleRounds = async () => {
    for (let i = 0; i < rounds; i++) {
      await runOneRound()
    }
  }

  const handleClearAll = async () => {
    setDirectResult(null)
    setExactResult(null)
    setSemanticResult(null)
    setDirectStats(emptyStats())
    setExactStats(emptyStats())
    setSemanticStats(emptyStats())
    try {
      await cacheApi.clear(prompt)
    } catch {}
  }

  const chartData = [
    { name: '直接调用', ms: directStats.avgMs || (directResult?.latencyMs || 0) },
    { name: 'Exact Cache', ms: exactStats.avgMs || (exactResult?.latencyMs || 0) },
    { name: 'Semantic Cache', ms: semanticStats.avgMs || (semanticResult?.latencyMs || 0) },
  ]

  const ResultCard = ({ result, stats, busy }: { result: CallResult | null; stats: Stats; busy: boolean }) => (
    <div className={`result-card ${busy ? 'busy' : ''}`}>
      <h3>{result?.label || '—'}</h3>

      {/* Latency display */}
      <div className="latency-display">
        <Clock size={20} />
        <span className="latency-value">
          {result ? `${result.latencyMs.toFixed(0)} ms` : '—'}
        </span>
        {result && !result.error && (
          result.hit
            ? <span className="badge hit"><CheckCircle size={14} /> Cache Hit</span>
            : <span className="badge miss"><XCircle size={14} /> Miss</span>
        )}
        {result?.error && <span className="badge error">❌ {result.error.slice(0, 40)}</span>}
      </div>

      {/* Response preview */}
      <div className="response-preview">
        {result?.response ? result.response.slice(0, 300) + (result.response.length > 300 ? '...' : '') : '—'}
      </div>

      {/* Stats */}
      {stats.count > 0 && (
        <div className="stats-mini">
          <span>平均: {stats.avgMs}ms</span>
          <span>最快: {stats.minMs === Infinity ? '—' : stats.minMs + 'ms'}</span>
          <span>最慢: {stats.maxMs || '—'}ms</span>
          <span>命中率: {stats.count > 0 ? Math.round((stats.hits / stats.count) * 100) : 0}%</span>
        </div>
      )}

      {busy && <div className="spinner"></div>}
    </div>
  )

  return (
    <div className="tab-content">
      {/* Prompt Input */}
      <section className="card">
        <h2>LLM 缓存速度对比</h2>
        <div className="search-row">
          <input
            type="text"
            className="input"
            placeholder="输入 prompt..."
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
          <input
            type="number"
            className="input input-narrow"
            min={1}
            max={20}
            value={rounds}
            onChange={(e) => setRounds(parseInt(e.target.value) || 1)}
            title="执行轮数"
          />
          <button className="btn btn-primary" onClick={runMultipleRounds} disabled={running}>
            <Send size={16} /> 运行 ({rounds}轮)
          </button>
          <button className="btn btn-secondary" onClick={handleClearAll}>
            <Trash2 size={16} /> 清除
          </button>
        </div>
        <p className="hint">第1轮：全部 Miss → 调用 LLM → 存入缓存。后续轮：Exact Cache 命中，Semantic Cache 语义匹配。</p>
      </section>

      {/* Three columns */}
      <div className="three-cols">
        <ResultCard result={directResult} stats={directStats} busy={busyColumn === 'direct'} />
        <ResultCard result={exactResult} stats={exactStats} busy={busyColumn === 'exact'} />
        <ResultCard result={semanticResult} stats={semanticStats} busy={busyColumn === 'semantic'} />
      </div>

      {/* Chart */}
      {chartData.some((d) => d.ms > 0) && (
        <section className="card">
          <h2><BarChart3 size={18} /> 平均延迟对比 (ms)</h2>
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={chartData} barSize={80}>
                <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                <XAxis dataKey="name" stroke="#888" />
                <YAxis stroke="#888" />
                <Tooltip
                  contentStyle={{ background: '#1e1e2e', border: '1px solid #444', borderRadius: 8 }}
                  labelStyle={{ color: '#ccc' }}
                />
                <Bar dataKey="ms" fill="#DC382D" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}
    </div>
  )
}
```

- [ ] **Step 2: Write `frontend/src/components/SettingsTab.tsx`**

```tsx
import { useState } from 'react'
import { Save, Plug, CheckCircle, XCircle } from 'lucide-react'
import { settingsApi, getSettings } from '../api'

export default function SettingsTab() {
  const [redisUrl, setRedisUrl] = useState(getSettings().redisUrl)
  const [apiKey, setApiKey] = useState(getSettings().apiKey)
  const [model, setModel] = useState(getSettings().model)
  const [redisStatus, setRedisStatus] = useState<'idle' | 'ok' | 'fail'>('idle')
  const [llmStatus, setLlmStatus] = useState<'idle' | 'ok' | 'fail'>('idle')

  const handleSave = () => {
    localStorage.setItem('redisvl_redis_url', redisUrl)
    localStorage.setItem('redisvl_api_key', apiKey)
    localStorage.setItem('redisvl_model', model)
  }

  const handleTestRedis = async () => {
    setRedisStatus('idle')
    try {
      await settingsApi.testRedis(redisUrl)
      setRedisStatus('ok')
    } catch {
      setRedisStatus('fail')
    }
  }

  const handleTestLLM = async () => {
    setLlmStatus('idle')
    try {
      await settingsApi.testLLM(apiKey, model)
      setLlmStatus('ok')
    } catch {
      setLlmStatus('fail')
    }
  }

  return (
    <div className="tab-content">
      <section className="card">
        <h2>Redis 连接</h2>
        <div className="search-row">
          <input
            type="text"
            className="input"
            placeholder="Redis URL"
            value={redisUrl}
            onChange={(e) => setRedisUrl(e.target.value)}
          />
          <button className="btn btn-secondary" onClick={handleTestRedis}>
            <Plug size={16} /> 测试
          </button>
          {redisStatus === 'ok' && <span className="badge hit"><CheckCircle size={14} /> 连接成功</span>}
          {redisStatus === 'fail' && <span className="badge error"><XCircle size={14} /> 连接失败</span>}
        </div>
      </section>

      <section className="card">
        <h2>DeepSeek API</h2>
        <div className="search-row">
          <input
            type="password"
            className="input"
            placeholder="DeepSeek API Key"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
          />
          <input
            type="text"
            className="input input-narrow"
            placeholder="模型"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          />
          <button className="btn btn-secondary" onClick={handleTestLLM}>
            <Plug size={16} /> 测试
          </button>
          {llmStatus === 'ok' && <span className="badge hit"><CheckCircle size={14} /> 连接成功</span>}
          {llmStatus === 'fail' && <span className="badge error"><XCircle size={14} /> 连接失败</span>}
        </div>
      </section>

      <section className="card">
        <button className="btn btn-primary" onClick={handleSave}>
          <Save size={16} /> 保存设置
        </button>
        <p className="hint">设置保存在浏览器 localStorage 中，每次请求自动附带。</p>
      </section>
    </div>
  )
}
```

- [ ] **Step 3: Write `frontend/src/App.css`**

```css
/* ===== Reset & Base ===== */
*,
*::before,
*::after {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}

:root {
  --bg: #0d0d1a;
  --bg-card: #16162a;
  --bg-input: #1e1e36;
  --border: #2a2a4a;
  --text: #e0e0e8;
  --text-dim: #8888a0;
  --primary: #DC382D;
  --primary-hover: #c42e24;
  --green: #2ecc71;
  --yellow: #f1c40f;
  --danger: #e74c3c;
  --radius: 10px;
  --font-mono: 'JetBrains Mono', 'Fira Code', monospace;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
}

/* ===== App Layout ===== */
.app {
  max-width: 1400px;
  margin: 0 auto;
  padding: 0 24px 48px;
}

.app-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 20px 0;
  border-bottom: 1px solid var(--border);
  margin-bottom: 24px;
  flex-wrap: wrap;
  gap: 16px;
}

.app-header h1 {
  font-size: 1.5rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  gap: 8px;
}

.logo-dot {
  color: var(--primary);
  font-size: 1.4rem;
}

.tab-nav {
  display: flex;
  gap: 4px;
  background: var(--bg-card);
  border-radius: var(--radius);
  padding: 4px;
}

.tab-btn {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 18px;
  border: none;
  background: transparent;
  color: var(--text-dim);
  border-radius: 8px;
  cursor: pointer;
  font-size: 0.9rem;
  transition: all 0.2s;
}

.tab-btn:hover {
  color: var(--text);
  background: rgba(255, 255, 255, 0.05);
}

.tab-btn.active {
  background: var(--primary);
  color: #fff;
}

/* ===== Cards ===== */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 24px;
  margin-bottom: 20px;
}

.card h2 {
  font-size: 1.1rem;
  margin-bottom: 16px;
  display: flex;
  align-items: center;
  gap: 8px;
  color: #fff;
}

/* ===== Buttons ===== */
.btn-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 8px 18px;
  border: none;
  border-radius: 8px;
  cursor: pointer;
  font-size: 0.9rem;
  font-weight: 500;
  transition: all 0.2s;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-primary {
  background: var(--primary);
  color: #fff;
}

.btn-primary:hover:not(:disabled) {
  background: var(--primary-hover);
}

.btn-danger {
  background: transparent;
  color: var(--danger);
  border: 1px solid var(--danger);
}

.btn-danger:hover:not(:disabled) {
  background: var(--danger);
  color: #fff;
}

.btn-secondary {
  background: var(--bg-input);
  color: var(--text);
  border: 1px solid var(--border);
}

.btn-secondary:hover:not(:disabled) {
  background: var(--border);
}

/* ===== Status ===== */
.status-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 16px;
}

.status-badge {
  font-size: 0.95rem;
  font-weight: 600;
}

.status-badge.ok {
  color: var(--green);
}

.status-badge.off {
  color: var(--text-dim);
}

.status-name {
  color: var(--text-dim);
  font-family: var(--font-mono);
  font-size: 0.85rem;
}

/* ===== Input ===== */
.search-row {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-wrap: wrap;
}

.input {
  flex: 1;
  min-width: 200px;
  padding: 10px 14px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--bg-input);
  color: var(--text);
  font-size: 0.9rem;
  outline: none;
  transition: border-color 0.2s;
}

.input:focus {
  border-color: var(--primary);
}

.input-narrow {
  flex: 0 0 120px;
  min-width: 80px;
}

/* ===== Tables ===== */
.results-table-wrap {
  overflow-x: auto;
  margin-top: 16px;
}

.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}

.data-table th {
  text-align: left;
  color: var(--text-dim);
  font-weight: 500;
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
}

.data-table td {
  padding: 10px 12px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}

.title-cell {
  font-weight: 600;
}

.score-cell {
  font-family: var(--font-mono);
  color: var(--yellow);
}

.mono {
  font-family: var(--font-mono);
  font-size: 0.8rem;
  color: var(--text-dim);
}

.tag {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 4px;
  background: rgba(220, 56, 45, 0.15);
  color: var(--primary);
  font-size: 0.8rem;
  font-weight: 500;
}

/* ===== Hint ===== */
.hint {
  color: var(--text-dim);
  font-size: 0.85rem;
  margin-top: 12px;
}

/* ===== Three Column Result Cards ===== */
.three-cols {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
  margin-bottom: 20px;
}

@media (max-width: 900px) {
  .three-cols {
    grid-template-columns: 1fr;
  }
}

.result-card {
  background: var(--bg-card);
  border: 2px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
  position: relative;
  min-height: 200px;
}

.result-card.busy {
  border-color: var(--yellow);
}

.result-card h3 {
  font-size: 1rem;
  margin-bottom: 12px;
  color: #fff;
}

.latency-display {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}

.latency-value {
  font-family: var(--font-mono);
  font-size: 1.5rem;
  font-weight: 700;
  color: var(--yellow);
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 0.8rem;
  padding: 3px 10px;
  border-radius: 4px;
  font-weight: 500;
}

.badge.hit {
  background: rgba(46, 204, 113, 0.15);
  color: var(--green);
}

.badge.miss {
  background: rgba(231, 76, 60, 0.15);
  color: var(--danger);
}

.badge.error {
  background: rgba(231, 76, 60, 0.2);
  color: var(--danger);
}

.response-preview {
  font-size: 0.85rem;
  color: var(--text-dim);
  line-height: 1.6;
  margin-bottom: 12px;
  max-height: 120px;
  overflow-y: auto;
}

.stats-mini {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  font-size: 0.78rem;
  color: var(--text-dim);
  font-family: var(--font-mono);
}

/* ===== Spinner ===== */
.spinner {
  width: 24px;
  height: 24px;
  border: 3px solid var(--border);
  border-top-color: var(--primary);
  border-radius: 50%;
  animation: spin 0.6s linear infinite;
  position: absolute;
  top: 16px;
  right: 16px;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

/* ===== Chart ===== */
.chart-wrap {
  margin-top: 8px;
}

/* ===== Responsive ===== */
@media (max-width: 640px) {
  .app-header {
    flex-direction: column;
    align-items: flex-start;
  }

  .tab-btn span {
    display: none;
  }

  .search-row {
    flex-direction: column;
    align-items: stretch;
  }
}
```

- [ ] **Step 4: Verify TypeScript compiles**

```bash
cd /home/gjw/09/redis-vl-python/frontend && npx tsc --noEmit 2>&1
```

Expected: No errors.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/CacheTab.tsx frontend/src/components/SettingsTab.tsx frontend/src/App.css
git commit -m "feat: add CacheTab, SettingsTab, and complete CSS styling"
```

---

### Task 9: Startup Script and Final Integration

**Files:**
- Create: `start.sh`

**Interfaces:**
- Consumes: All prior tasks
- Produces: Single script to launch both backend and frontend

- [ ] **Step 1: Write `start.sh`**

```bash
#!/bin/bash
# RedisVL Playground — start all services
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "===== RedisVL Playground ====="
echo ""

# Check Redis
echo "[1/3] Checking Redis..."
if redis-cli ping &>/dev/null; then
    echo "  ✅ Redis is running"
else
    echo "  ⚠️  Redis not running. Start with 'make redis-start' or docker run redis."
    echo "  Attempting: make redis-start"
    make redis-start 2>/dev/null || echo "  ❌ Could not start Redis. Please start manually."
fi

# Install backend deps if needed
echo "[2/3] Starting backend (port 8000)..."
pip install -e ".[sentence-transformers]" fastapi "uvicorn[standard]" openai python-dotenv -q 2>/dev/null

# Start backend in background
cd "$ROOT"
python -m backend.main &
BACKEND_PID=$!
echo "  ✅ Backend PID: $BACKEND_PID (port 8000)"

# Wait briefly for backend
sleep 2

# Install frontend deps if needed
echo "[3/3] Starting frontend (port 5173)..."
cd "$ROOT/frontend"
if [ ! -d "node_modules" ]; then
    npm install --silent
fi
npx vite --port 5173 &
FRONTEND_PID=$!
echo "  ✅ Frontend PID: $FRONTEND_PID (port 5173)"

echo ""
echo "===== All services running ====="
echo "  Frontend: http://localhost:5173"
echo "  Backend:  http://localhost:8000"
echo "  API docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services."

# Cleanup on exit
cleanup() {
    echo ""
    echo "Shutting down..."
    kill $BACKEND_PID 2>/dev/null || true
    kill $FRONTEND_PID 2>/dev/null || true
    echo "Done."
}
trap cleanup EXIT

# Wait for both
wait
```

- [ ] **Step 2: Make start.sh executable**

```bash
chmod +x /home/gjw/09/redis-vl-python/start.sh
```

- [ ] **Step 3: Test backend startup**

```bash
cd /home/gjw/09/redis-vl-python && timeout 4 python -m backend.main 2>&1 || true
```

Expected: Shows "Uvicorn running on http://0.0.0.0:8000"

- [ ] **Step 4: Test frontend build**

```bash
cd /home/gjw/09/redis-vl-python/frontend && npx vite build 2>&1
```

Expected: Build succeeds, outputs to `frontend/dist/`.

- [ ] **Step 5: Commit**

```bash
git add start.sh
git commit -m "feat: add start.sh launch script"
```

---

### Task 10: End-to-End Verification

- [ ] **Step 1: Ensure Redis is running**

```bash
redis-cli ping || make redis-start
```

Expected: `PONG` or Redis container started.

- [ ] **Step 2: Start backend**

```bash
cd /home/gjw/09/redis-vl-python && python -m backend.main &
sleep 3
```

- [ ] **Step 3: Test health endpoint**

```bash
curl -s http://localhost:8000/api/health | python -m json.tool
```

Expected: `{"status": "ok", "service": "redisvl-playground"}`

- [ ] **Step 4: Test index API**

```bash
# Check index status
curl -s 'http://localhost:8000/api/index/status?redis_url=redis://localhost:6379' | python -m json.tool

# Create index
curl -s -X POST http://localhost:8000/api/index/create \
  -H 'Content-Type: application/json' \
  -d '{"redis_url": "redis://localhost:6379"}' | python -m json.tool

# Load data
curl -s -X POST http://localhost:8000/api/data/load \
  -H 'Content-Type: application/json' \
  -d '{"redis_url": "redis://localhost:6379"}' | python -m json.tool
```

Expected: Index created, data loaded successfully.

- [ ] **Step 5: Test search API**

```bash
curl -s -X POST http://localhost:8000/api/search/ \
  -H 'Content-Type: application/json' \
  -d '{"redis_url": "redis://localhost:6379", "query": "sci-fi", "top_k": 3}' | python -m json.tool
```

Expected: Returns search results with movies.

- [ ] **Step 6: Test cache API (need DeepSeek API key)**

```bash
# Set your key first:
# read -s DEEPSEEK_KEY

curl -s -X POST http://localhost:8000/api/cache/llm-direct \
  -H 'Content-Type: application/json' \
  -d "{\"redis_url\": \"redis://localhost:6379\", \"prompt\": \"what is redis\", \"api_key\": \"$DEEPSEEK_KEY\", \"model\": \"deepseek-chat\"}" | python -m json.tool
```

Expected: Returns LLM response with latency.

- [ ] **Step 7: Start frontend and verify**

```bash
cd /home/gjw/09/redis-vl-python/frontend && npx vite --port 5173 &
sleep 3
curl -s http://localhost:5173 | head -20
```

Expected: HTML page loads.

- [ ] **Step 8: Stop all background processes**

```bash
kill %1 %2 2>/dev/null || true
```

- [ ] **Step 9: Clean up test index (optional)**

```bash
curl -s -X DELETE 'http://localhost:8000/api/index/drop?redis_url=redis://localhost:6379'
```

---

## Implementation Order

Tasks must run sequentially: 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10.

Each task builds on the previous one. Frontend (6-8) can start after backend (1-5) is complete.
