"""Index management API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.redis_service import RedisService, DEFAULT_INDEX_NAME

router = APIRouter(prefix="/api/index", tags=["index"])


class CreateIndexRequest(BaseModel):
    redis_url: str = "redis://localhost:6379"
    index_name: str = DEFAULT_INDEX_NAME
    prefix: str = "doc"
    vector_dims: int = 4


@router.get("/list")
def list_indexes(redis_url: str = "redis://localhost:6379"):
    """List all vector search indexes."""
    try:
        return {"indexes": RedisService.list_indexes(redis_url)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/create")
def create_index(settings: CreateIndexRequest):
    """Create a search index."""
    try:
        result = RedisService.create_index(
            settings.redis_url, settings.index_name, settings.prefix, settings.vector_dims
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/drop")
def drop_index(redis_url: str = "redis://localhost:6379",
               index_name: str = DEFAULT_INDEX_NAME):
    """Drop a search index."""
    try:
        result = RedisService.drop_index(redis_url, index_name)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
def index_status(redis_url: str = "redis://localhost:6379",
                 index_name: str = DEFAULT_INDEX_NAME):
    """Get index status."""
    try:
        return RedisService.index_status(redis_url, index_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
