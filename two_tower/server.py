"""REST API for a trained :class:`~two_tower.recommender.Recommender`.

Run with ``two-tower serve --model models/jobs`` (needs ``pip install
'two-tower-recommender[serve]'``), then open ``http://localhost:8000/docs``.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Union

from .recommender import Recommender

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - optional dependency
    raise ImportError("The API server needs extras: pip install 'two-tower-recommender[serve]'") from exc

RecordIn = Union[str, dict[str, Any]]


class RecommendRequest(BaseModel):
    query: Optional[RecordIn] = Field(None, description="Free text or a dict of fields (a new, unseen query).")
    query_id: Optional[str] = Field(None, description="Id of a known query (alternative to `query`).")
    k: int = Field(10, ge=1, le=1000)
    exclude: list[str] = Field(default_factory=list, description="Item ids to never return.")
    explain: bool = True


class ReverseRequest(BaseModel):
    item: Optional[RecordIn] = None
    item_id: Optional[str] = None
    k: int = Field(10, ge=1, le=1000)
    explain: bool = True


class AddItemsRequest(BaseModel):
    items: dict[str, RecordIn]


def create_app(rec: Recommender) -> FastAPI:
    app = FastAPI(
        title="Two-Tower Recommender",
        description="Fast two-tower retrieval: send a query (text or fields), get the best-matching items.",
        version="0.2.0",
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "items": len(rec.items), "queries": len(rec.queries), "vocab": len(rec.itos)}

    @app.post("/recommend")
    def recommend(req: RecommendRequest) -> dict[str, Any]:
        query = _pick(req.query, req.query_id, rec.queries, "query")
        matches = rec.recommend(query, k=req.k, exclude=req.exclude, explain=req.explain)
        return {"results": [m.to_dict() for m in matches]}

    @app.post("/recommend_queries")
    def recommend_queries(req: ReverseRequest) -> dict[str, Any]:
        item = _pick(req.item, req.item_id, rec.items, "item")
        return {"results": [m.to_dict() for m in rec.recommend_queries(item, k=req.k, explain=req.explain)]}

    @app.get("/items/{item_id}")
    def get_item(item_id: str) -> dict[str, Any]:
        if item_id not in rec.items:
            raise HTTPException(404, f"unknown item {item_id!r}")
        return {"id": item_id, "record": rec.items[item_id]}

    @app.get("/items/{item_id}/similar")
    def similar(item_id: str, k: int = 10) -> dict[str, Any]:
        if item_id not in rec.items:
            raise HTTPException(404, f"unknown item {item_id!r}")
        return {"results": [m.to_dict() for m in rec.similar_items(item_id, k=k, explain=True)]}

    @app.post("/items")
    def add_items(req: AddItemsRequest) -> dict[str, Any]:
        rec.add_items(req.items)
        return {"added": len(req.items), "items": len(rec.items)}

    @app.delete("/items/{item_id}")
    def delete_item(item_id: str) -> dict[str, Any]:
        if item_id not in rec.items:
            raise HTTPException(404, f"unknown item {item_id!r}")
        rec.remove_items([item_id])
        return {"deleted": item_id, "items": len(rec.items)}

    return app


def _pick(record, record_id, store, name):
    if record_id is not None:
        if record_id not in store:
            raise HTTPException(404, f"unknown {name}_id {record_id!r}")
        return record_id
    if record is None or (isinstance(record, str) and not record.strip()):
        raise HTTPException(422, f"provide `{name}` or `{name}_id`")
    return record


def app_from_env() -> FastAPI:
    """ASGI factory: ``uvicorn --factory two_tower.server:app_from_env`` (reads ``MODEL_DIR``)."""
    return create_app(Recommender.load(os.environ.get("MODEL_DIR", "models/jobs"), device="cpu"))
