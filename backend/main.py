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
