"""Vector search API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.redis_service import RedisService, DEFAULT_INDEX_NAME

router = APIRouter(prefix="/api/search", tags=["search"])


class SearchRequest(BaseModel):
    redis_url: str = "redis://localhost:6379"
    index_name: str = DEFAULT_INDEX_NAME
    query: str
    top_k: int = 5


@router.post("/")
def vector_search(req: SearchRequest):
    """Run vector similarity search."""
    try:
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="Query text required.")
        return RedisService.vector_search(
            req.redis_url, req.index_name, req.query, req.top_k
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
