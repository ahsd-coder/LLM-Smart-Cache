# RedisVL Playground Design Spec

**Date:** 2026-07-06
**Status:** Approved

## Overview

Build an interactive web playground for RedisVL that demonstrates core features with sample data, including LLM direct-call vs Redis-cached-call speed comparison.

## Architecture

```
React + Vite (frontend/)  ←→  FastAPI Backend (backend/)  ←→  Redis + DeepSeek API
    localhost:5173                  localhost:8000
```

- **Frontend:** React + Vite, 3-tab SPA, lives in `frontend/`, dev server on **port 5173**
- **Backend:** FastAPI REST API, lives in `backend/`, runs on **port 8000** (`uvicorn main:app --port 8000`), serves frontend static files in production
- **Redis:** Local Redis instance on **port 6379** (started via `make redis-start` or direct)
- **LLM:** DeepSeek API (compatible with OpenAI SDK, base_url override)
- **Dev proxy:** Vite proxies `/api/*` → `http://localhost:8000` to avoid CORS issues

## Pages / Tabs

### Tab 1 — 索引与数据管理 (Index & Data Explorer)

- **Index creation:** Create/drop vector index with predefined movie schema (from `demo_run.py`)
- **Data loading:** Load 8 sample movies into Redis
- **Vector search:** Input query text → vectorize → search → display results in table
- **Data browser:** Table view of all indexed data

### Tab 2 — 缓存速度对比 (Cache Speed Comparison) ⭐

- **Three columns side-by-side:**
  1. Direct LLM call (no cache)
  2. SemanticCache call (semantic similarity matching)
  3. LLMCache call (exact matching)
- **Each call displays:** response text, latency (ms), cache hit/miss status
- **Stats panel:** accumulated stats — avg/min/max latency, hit rate
- **Multi-round testing:** button to run N rounds and collect stats
- **Visual chart:** bar chart comparing latencies across methods

### Tab 3 — 设置 (Settings)

- Redis URL input (default: `redis://localhost:6379`)
- DeepSeek API Key input
- DeepSeek model selection (default: `deepseek-chat`)
- Connection test button

## Backend API Endpoints

```
POST /api/index/create          — Create index
DELETE /api/index/drop          — Drop index
GET  /api/index/status          — Check if index exists

POST /api/data/load             — Load sample movies
GET  /api/data/list             — List all data

POST /api/search                — Vector search

POST /api/cache/llm-direct      — Direct LLM call (DeepSeek)
POST /api/cache/semantic        — SemanticCache call + store
POST /api/cache/llmcache        — LLMCache call + store

GET  /api/cache/stats           — Cache stats (hits, misses)

GET  /api/settings/test-redis   — Test Redis connection
GET  /api/settings/test-llm     — Test DeepSeek connection
```

## Key Design Decisions

1. **DeepSeek via OpenAI SDK:** DeepSeek API is OpenAI-compatible. Use `openai.OpenAI(base_url="https://api.deepseek.com", api_key=...)`
2. **Single port serving:** FastAPI serves both API and static frontend files in production. In dev, Vite dev server proxies to FastAPI.
3. **Minimal state:** No database — Redis is the state store. Settings stored in browser localStorage, sent with each request.
4. **Sample data:** Reuse the 8 movies from `demo_run.py`. For vectorization in search, use a simple text-to-vector approach or DeepSeek embeddings.

## Files Structure

```
frontend/
├── package.json
├── vite.config.ts
├── index.html
├── src/
│   ├── main.tsx
│   ├── App.tsx
│   ├── api.ts              — API client
│   ├── components/
│   │   ├── IndexTab.tsx     — Tab 1
│   │   ├── CacheTab.tsx     — Tab 2 (speed comparison)
│   │   └── SettingsTab.tsx  — Tab 3
│   └── styles/
│       └── index.css

backend/
├── main.py                  — FastAPI app entry
├── requirements.txt         — Python deps
├── api/
│   ├── index.py             — Index endpoints
│   ├── data.py              — Data endpoints
│   ├── search.py            — Search endpoints
│   ├── cache.py             — Cache + LLM endpoints
│   └── settings.py          — Settings endpoints
└── services/
    ├── redis_service.py     — RedisVL wrapper
    └── llm_service.py       — DeepSeek client
```

## Dependencies

**Backend (Python):**
- fastapi, uvicorn
- redisvl (local package, editable install)
- openai (for DeepSeek)
- numpy

**Frontend (Node):**
- react, react-dom
- vite, @vitejs/plugin-react
- recharts (for charts)
- lucide-react (for icons)

## Non-Goals

- No authentication / user management
- No production deployment configuration
- No real-time streaming (SSE/WebSocket)
- No multi-tenancy
- Not a replacement for RedisInsight
