"""Data management API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.services.redis_service import RedisService, DEFAULT_INDEX_NAME

router = APIRouter(prefix="/api/data", tags=["data"])


class DataRequest(BaseModel):
    redis_url: str = "redis://localhost:6379"
    index_name: str = DEFAULT_INDEX_NAME


class AddDocumentRequest(BaseModel):
    redis_url: str = "redis://localhost:6379"
    index_name: str = DEFAULT_INDEX_NAME
    title: str
    genre: str = ""
    year: int = 2024
    rating: float = 0.0


@router.post("/load")
def load_data(settings: DataRequest):
    """Load sample movie data into an index."""
    try:
        result = RedisService.load_sample_data(settings.redis_url, settings.index_name)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/add")
def add_document(req: AddDocumentRequest):
    """Add a single document to an index."""
    try:
        if not req.title.strip():
            raise HTTPException(status_code=400, detail="Title is required.")
        doc = {"title": req.title, "genre": req.genre,
               "year": req.year, "rating": req.rating}
        result = RedisService.add_document(req.redis_url, req.index_name, doc)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list")
def list_data(redis_url: str = "redis://localhost:6379",
              index_name: str = DEFAULT_INDEX_NAME):
    """List all data in an index."""
    try:
        return RedisService.list_data(redis_url, index_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
