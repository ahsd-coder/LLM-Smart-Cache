"""RedisVL wrapper service - index management, search, exact cache."""

import hashlib
import json
import os
from typing import Any
from urllib import request

import numpy as np
import redis

from redisvl.index import SearchIndex
from redisvl.query import VectorQuery
from redisvl.schema import IndexSchema
from redisvl.utils.log import get_logger

logger = get_logger("[Playground]")

# Ollama embedding config (matches llm_service.py)
OLLAMA_EMBED_URL = os.environ.get(
    "OLLAMA_EMBED_URL", "http://localhost:11435/api/embed"
)
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_EMBED_DIMS = 768


def _ollama_embed(text: str) -> list[float]:
    """Call Ollama embedding API. Returns a 768-dim vector."""
    data = json.dumps({"model": OLLAMA_EMBED_MODEL, "input": text}).encode()
    req = request.Request(
        OLLAMA_EMBED_URL, data=data, headers={"Content-Type": "application/json"}
    )
    opener = request.build_opener(request.ProxyHandler({}))
    with opener.open(req, timeout=30) as resp:
        body = json.loads(resp.read())
    return body["embeddings"][0]


# Sample data for semantic-cache-type indexes (prompt + response + vector)
SAMPLE_CACHE_ENTRIES = [
    {
        "prompt": "什么是 Redis？",
        "response": "Redis 是一个开源的内存数据结构存储系统，常用作数据库、缓存和消息代理。它支持字符串、哈希、列表、集合、有序集合等多种数据结构。",
    },
    {
        "prompt": "解释一下向量数据库",
        "response": "向量数据库是一种专门存储和检索向量嵌入（vector embedding）的数据库。它将文本、图像等数据转换为高维向量，语义相似的内容在向量空间中距离更近，从而实现语义搜索。",
    },
    {
        "prompt": "什么是 RAG？",
        "response": "RAG（Retrieval-Augmented Generation，检索增强生成）是一种将信息检索与文本生成相结合的 AI 技术。它先从知识库中检索相关文档，然后基于这些文档生成准确回答，有效减少了 LLM 的幻觉问题。",
    },
    {
        "prompt": "Redis 和传统数据库的区别",
        "response": "Redis 是内存数据库，数据存储在 RAM 中，读写速度极快（微秒级），适合缓存、会话管理、实时计数等场景。MySQL/PostgreSQL 等传统数据库数据在磁盘上，支持复杂 SQL 查询和事务，适合持久化存储。",
    },
    {
        "prompt": "解释一下语义缓存",
        "response": "语义缓存与传统的精确匹配缓存不同，它使用向量嵌入来判断新查询是否与缓存中的查询语义相似。即使表述不同但意思相近，也能命中缓存返回已有结果，大幅减少 LLM API 调用成本。",
    },
]

SAMPLE_MOVIES = [
    {
        "title": "Inception",
        "genre": "sci-fi",
        "year": 2010,
        "rating": 8.8,
        "embedding": [0.1, 0.8, 0.1, 0.5],
    },
    {
        "title": "Interstellar",
        "genre": "sci-fi",
        "year": 2014,
        "rating": 8.7,
        "embedding": [0.2, 0.7, 0.2, 0.4],
    },
    {
        "title": "The Godfather",
        "genre": "crime",
        "year": 1972,
        "rating": 9.2,
        "embedding": [0.9, 0.1, 0.3, 0.1],
    },
    {
        "title": "The Dark Knight",
        "genre": "action",
        "year": 2008,
        "rating": 9.0,
        "embedding": [0.3, 0.6, 0.7, 0.2],
    },
    {
        "title": "Pulp Fiction",
        "genre": "crime",
        "year": 1994,
        "rating": 8.9,
        "embedding": [0.8, 0.2, 0.5, 0.1],
    },
    {
        "title": "The Matrix",
        "genre": "sci-fi",
        "year": 1999,
        "rating": 8.7,
        "embedding": [0.1, 0.9, 0.1, 0.3],
    },
    {
        "title": "Fight Club",
        "genre": "drama",
        "year": 1999,
        "rating": 8.8,
        "embedding": [0.5, 0.3, 0.8, 0.1],
    },
    {
        "title": "Goodfellas",
        "genre": "crime",
        "year": 1990,
        "rating": 8.7,
        "embedding": [0.9, 0.1, 0.1, 0.2],
    },
]

DEFAULT_INDEX_NAME = "demo-movie-idx"
DEFAULT_PREFIX = "doc"
DEFAULT_VECTOR_DIMS = 4


def _build_schema_dict(name: str, prefix: str, vector_dims: int) -> dict:
    """Build an IndexSchema dict with text/tag/numeric/vector fields."""
    return {
        "index": {"name": name, "prefix": prefix, "storage_type": "json"},
        "fields": [
            {"name": "title", "type": "text"},
            {"name": "genre", "type": "tag"},
            {"name": "year", "type": "numeric"},
            {"name": "rating", "type": "numeric"},
            {
                "name": "embedding",
                "type": "vector",
                "attrs": {
                    "algorithm": "flat",
                    "dims": vector_dims,
                    "distance_metric": "cosine",
                    "datatype": "float32",
                },
            },
        ],
    }


def _simple_text_vector(text: str, dims: int = 4) -> list[float]:
    """Generate a simple dim-dim pseudo-embedding from text using hash."""
    h = hashlib.md5(text.encode()).digest()
    vec = [(b / 255.0) for b in h[:dims]]
    # pad if hash is shorter than dims
    while len(vec) < dims:
        h2 = hashlib.md5(f"{text}:{len(vec)}".encode()).digest()
        vec.append(h2[0] / 255.0)
    norm = np.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


class RedisService:
    """Encapsulates RedisVL index operations and exact-match caching."""

    # ---- Index management ----

    @staticmethod
    def _get_schema(
        name: str, prefix: str = DEFAULT_PREFIX, vector_dims: int = DEFAULT_VECTOR_DIMS
    ) -> IndexSchema:
        return IndexSchema.from_dict(_build_schema_dict(name, prefix, vector_dims))

    @staticmethod
    def list_indexes(redis_url: str) -> list[dict]:
        """List all vector search indexes in Redis."""
        try:
            r = redis.from_url(redis_url)
            from redis.commands.search import SearchCommands

            # FT._LIST returns list of index names
            indexes = r.execute_command("FT._LIST")
            result = []
            for name in indexes:
                name = name.decode() if isinstance(name, bytes) else name
                try:
                    info = r.ft(name).info()
                    result.append(
                        {
                            "name": name,
                            "num_docs": int(info.get("num_docs", 0)),
                            "prefix": (
                                str(
                                    info.get("index_definition", {}).get(
                                        "prefixes", ["?"]
                                    )[0]
                                )
                                if isinstance(info.get("index_definition"), dict)
                                else "?"
                            ),
                        }
                    )
                except Exception:
                    result.append({"name": name, "num_docs": 0, "prefix": "?"})
            return result
        except Exception:
            return []

    @staticmethod
    def create_index(
        redis_url: str,
        index_name: str = DEFAULT_INDEX_NAME,
        prefix: str = DEFAULT_PREFIX,
        vector_dims: int = DEFAULT_VECTOR_DIMS,
    ) -> dict:
        """Create a search index. Returns status dict."""
        schema = RedisService._get_schema(index_name, prefix, vector_dims)
        index = SearchIndex(schema=schema, redis_url=redis_url)
        if index.exists():
            return {
                "status": "exists",
                "message": f"Index '{index_name}' already exists.",
                "name": index_name,
            }
        index.create()
        return {
            "status": "created",
            "message": f"Index '{index_name}' created.",
            "name": index.name,
        }

    @staticmethod
    def drop_index(redis_url: str, index_name: str = DEFAULT_INDEX_NAME) -> dict:
        """Drop a search index. Returns status dict."""
        try:
            index = SearchIndex.from_existing(index_name, redis_url=redis_url)
            index.delete(drop=True)
            return {"status": "deleted", "message": f"Index '{index_name}' deleted."}
        except Exception:
            return {
                "status": "not_found",
                "message": f"Index '{index_name}' not found.",
            }

    @staticmethod
    def index_status(redis_url: str, index_name: str = DEFAULT_INDEX_NAME) -> dict:
        """Check if the index exists and return its info."""
        schema = RedisService._get_schema(
            index_name, prefix=DEFAULT_PREFIX, vector_dims=DEFAULT_VECTOR_DIMS
        )
        index = SearchIndex(schema=schema, redis_url=redis_url)
        exists = index.exists()
        if exists:
            existing = SearchIndex.from_existing(index_name, redis_url=redis_url)
            try:
                info = existing.info()
                fields = []
                if hasattr(existing, "schema") and existing.schema:
                    fields = list(existing.schema.field_names)
                return {
                    "exists": True,
                    "name": index_name,
                    "storage_type": existing.storage_type,
                    "prefix": existing.prefix,
                    "num_docs": info.get("num_docs", 0) if info else 0,
                    "fields": fields,
                }
            except Exception:
                return {
                    "exists": True,
                    "name": index_name,
                    "storage_type": "?",
                    "prefix": "?",
                    "num_docs": 0,
                    "fields": [],
                }
        return {"exists": False, "name": index_name}

    @staticmethod
    def _validate_movie_index(index: SearchIndex) -> None:
        """Validate that the index has the expected movie schema fields."""
        field_names = set(index.schema.field_names)
        required = {"title", "embedding"}
        missing = required - field_names
        if missing:
            raise ValueError(
                f"Index '{index.name}' does not have the expected movie schema fields: "
                f"{', '.join(sorted(missing))}. "
                f"Sample data can only be loaded into indexes with 'title' (text) and "
                f"'embedding' (vector) fields. "
                f"Available fields: {', '.join(sorted(field_names))}."
            )

    @staticmethod
    def _detect_index_type(index: SearchIndex) -> str:
        """Detect the type of an index based on its schema fields. Returns 'movie', 'cache', or 'unknown'."""
        field_names = set(index.schema.field_names)
        if {"title", "embedding"}.issubset(field_names):
            return "movie"
        if {"prompt", "response", "prompt_vector"}.issubset(field_names):
            return "cache"
        return "unknown"

    @staticmethod
    def _discover_vector_field(index: SearchIndex) -> str:
        """Discover the first vector field name from the index schema."""
        from redisvl.schema.fields import FieldTypes

        for fname, fdef in index.schema.fields.items():
            if getattr(fdef, "type", None) == FieldTypes.VECTOR:
                return fname
        raise ValueError(
            f"Index '{index.name}' has no vector field. "
            f"Vector search requires a vector field in the schema."
        )

    @staticmethod
    def _get_vector_dims(index: SearchIndex) -> int:
        """Read the vector dimensions from the index schema."""
        for fname, fdef in index.schema.fields.items():
            if hasattr(fdef, "attrs") and fdef.attrs and hasattr(fdef.attrs, "dims"):
                return fdef.attrs.dims
        return DEFAULT_VECTOR_DIMS

    @staticmethod
    def load_sample_data(redis_url: str, index_name: str = DEFAULT_INDEX_NAME) -> dict:
        """Load sample data into the index, auto-detecting the index type."""
        try:
            index = SearchIndex.from_existing(index_name, redis_url=redis_url)
        except Exception:
            RedisService.create_index(redis_url, index_name, DEFAULT_PREFIX, 4)
            index = SearchIndex.from_existing(index_name, redis_url=redis_url)

        index_type = RedisService._detect_index_type(index)

        if index_type == "movie":
            return RedisService._load_movie_data(index)
        elif index_type == "cache":
            return RedisService._load_cache_data(index)
        else:
            raise ValueError(
                f"Index '{index.name}' has an unrecognized schema. "
                f"Sample data supports: movie indexes (title+embedding) or "
                f"cache indexes (prompt+response+prompt_vector). "
                f"Available fields: {', '.join(sorted(index.schema.field_names))}."
            )

    @staticmethod
    def _load_movie_data(index: SearchIndex) -> dict:
        """Load 8 sample movies into a movie-type index."""
        vector_dims = RedisService._get_vector_dims(index)

        adapted = []
        for movie in SAMPLE_MOVIES:
            m = dict(movie)
            emb = list(m["embedding"])
            while len(emb) < vector_dims:
                emb.append(emb[len(emb) % 4] * 0.9)
            m["embedding"] = emb[:vector_dims]
            adapted.append(m)

        keys = index.load(adapted, id_field="title")
        return {"status": "loaded", "count": len(keys), "keys": keys, "type": "movie"}

    @staticmethod
    def _load_cache_data(index: SearchIndex) -> dict:
        """Load sample prompt-response pairs into a cache-type index using real Ollama embeddings."""
        from redisvl.redis.utils import array_to_buffer

        entries = []
        for entry in SAMPLE_CACHE_ENTRIES:
            e = dict(entry)
            # Embed the prompt with Ollama for real semantic vectors, then convert to bytes
            e["prompt_vector"] = array_to_buffer(
                _ollama_embed(e["prompt"]), dtype="float32"
            )
            e["inserted_at"] = __import__("time").time()
            e["updated_at"] = e["inserted_at"]
            entries.append(e)

        keys = index.load(entries, id_field="prompt")
        return {"status": "loaded", "count": len(keys), "keys": keys, "type": "cache"}

    @staticmethod
    def add_document(
        redis_url: str, index_name: str, doc: dict, doc_id: str = ""
    ) -> dict:
        """Add a single document to an index. Auto-generates vector from title."""
        try:
            index = SearchIndex.from_existing(index_name, redis_url=redis_url)
        except Exception as e:
            return {"status": "error", "message": f"Index not found: {str(e)}"}

        # Validate that this is a movie-type index
        try:
            RedisService._validate_movie_index(index)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        # Discover vector field and dimensions from schema
        vector_field_name = RedisService._discover_vector_field(index)
        vector_dims = RedisService._get_vector_dims(index)

        # Generate vector from title text: prefer Ollama, fall back to hash
        title = doc.get("title", doc.get("text", doc_id or "untitled"))
        if vector_dims == OLLAMA_EMBED_DIMS:
            try:
                doc[vector_field_name] = _ollama_embed(str(title))
            except Exception:
                doc[vector_field_name] = _simple_text_vector(
                    str(title), dims=vector_dims
                )
        else:
            doc[vector_field_name] = _simple_text_vector(str(title), dims=vector_dims)

        # Ensure title exists (needed as id_field)
        if not doc.get("title"):
            doc["title"] = doc_id or str(title)[:32]

        keys = index.load([doc], id_field="title")
        return {
            "status": "added",
            "key": keys[0] if keys else "",
            "title": doc.get("title", ""),
        }

    @staticmethod
    def list_data(redis_url: str, index_name: str = DEFAULT_INDEX_NAME) -> dict:
        """List all documents in the index using FT.SEARCH *."""
        try:
            index = SearchIndex.from_existing(index_name, redis_url=redis_url)
        except Exception:
            return {"data": [], "count": 0}

        try:
            r = redis.from_url(redis_url)
            result = r.ft(index_name).search("*")
            docs = []
            storage_type = (
                index.storage_type.value
                if hasattr(index, "storage_type")
                else "json"
            )

            for doc in result.docs:
                d = {"key": doc.id}

                if storage_type == "json":
                    # JSON storage: fields are in doc.json
                    import json

                    raw = (
                        json.loads(doc.json)
                        if hasattr(doc, "json") and doc.json
                        else {}
                    )
                    d.update(raw)
                else:
                    # Hash storage: fields are direct attributes on the doc
                    skip = {"id", "payload", "json"}
                    for k, v in doc.__dict__.items():
                        if k not in skip and not k.startswith("_"):
                            # Decode bytes values
                            if isinstance(v, bytes):
                                try:
                                    v = v.decode("utf-8")
                                except UnicodeDecodeError:
                                    v = f"<binary {len(v)} bytes>"
                            d[k] = v
                docs.append(d)
            return {"data": docs, "count": result.total}
        except Exception:
            # Fallback: use index.fetch with known keys
            try:
                all_keys = []
                cursor = 0
                r = redis.from_url(redis_url)
                prefix = index.prefix if hasattr(index, "prefix") else "doc"
                pattern = f"{prefix}*"
                while True:
                    cursor, keys = r.scan(cursor=cursor, match=pattern, count=100)
                    all_keys.extend(keys)
                    if cursor == 0:
                        break
                # Remove prefix from keys to get IDs
                items = []
                for key in all_keys[:50]:  # limit to 50
                    key_str = key.decode() if isinstance(key, bytes) else key
                    id_val = key_str
                    if isinstance(prefix, str) and key_str.startswith(prefix + ":"):
                        id_val = key_str[len(prefix) + 1 :]
                    data = index.fetch(id_val)
                    if data:
                        items.append(data)
                return {"data": items, "count": len(items)}
            except Exception:
                return {"data": [], "count": 0}

    @staticmethod
    def vector_search(
        redis_url: str,
        index_name: str = DEFAULT_INDEX_NAME,
        query_text: str = "",
        top_k: int = 5,
    ) -> dict:
        """Run vector search against an index. Dynamically adapts to the index schema."""
        try:
            index = SearchIndex.from_existing(index_name, redis_url=redis_url)
        except Exception as e:
            return {"error": str(e), "results": []}

        # Dynamically discover vector field and dimensions from schema
        try:
            vector_field_name = RedisService._discover_vector_field(index)
            dims = RedisService._get_vector_dims(index)
        except ValueError as e:
            return {"error": str(e), "results": []}

        # Collect non-vector fields from the schema as return fields
        from redisvl.schema.fields import FieldTypes

        all_fields = list(index.schema.field_names)
        return_fields = [
            f
            for f in all_fields
            if f != vector_field_name
            and getattr(index.schema.fields.get(f), "type", None) != FieldTypes.VECTOR
        ]

        # Embed query text: prefer Ollama for real semantic search, fall back to hash
        embed_method = "hash"
        if dims == OLLAMA_EMBED_DIMS:
            try:
                vector = _ollama_embed(query_text)
                embed_method = "ollama"
            except Exception as e:
                logger.warning(
                    f"Ollama embed failed ({e}), falling back to hash-based pseudo-embedding"
                )
                vector = _simple_text_vector(query_text, dims=dims)
        else:
            vector = _simple_text_vector(query_text, dims=dims)

        query = VectorQuery(
            vector=vector,
            vector_field_name=vector_field_name,
            return_fields=return_fields,
            num_results=top_k,
            return_score=True,
        )
        raw = index.query(query)
        results = []
        for r in raw:
            item = {}
            for field in return_fields:
                item[field] = r.get(field, "")
            item["score"] = round(float(r.get("vector_distance", 0)), 4)
            results.append(item)
        return {
            "results": results,
            "count": len(results),
            "query": query_text,
            "index": index_name,
            "fields": return_fields,
            "embed_method": embed_method,
        }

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
        return {
            "prompt": data.get("prompt", ""),
            "response": data.get("response", ""),
            "hit": True,
            "key": key,
        }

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
