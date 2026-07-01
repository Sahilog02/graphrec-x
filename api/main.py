"""
Serves the trained 3-stage funnel behind a REST API.

    GET /recommend/{user_idx}?k=10   -> ranked recommendations, Redis-cached
    GET /health                      -> liveness + loaded artifact sizes

Run locally:
    uvicorn api.main:app --reload --port 8000
"""
import os

import yaml
from fastapi import FastAPI, HTTPException

from api.cache import RecommendationCache
from api.schemas import HealthResponse, RecommendationResponse, RecommendedItem
from src.retrieval.funnel import RecommendationFunnel, load_artifacts

app = FastAPI(title="GraphRec-X", description="Heterogeneous-GNN-powered recommendation funnel")

_state = {}  # holds funnel + cache, populated on startup


@app.on_event("startup")
def load_funnel():
    cfg = yaml.safe_load(open(os.getenv("CONFIG_PATH", "config/config.yaml")))
    artifacts = load_artifacts(cfg["paths"]["artifacts_dir"], cfg["paths"]["processed_dir"])
    funnel = RecommendationFunnel(
        artifacts,
        stage1_k=cfg["funnel"]["stage1_k"],
        stage2_k=cfg["funnel"]["stage2_k"],
        final_k=cfg["funnel"]["final_k"],
    )
    _state["funnel"] = funnel
    _state["cache"] = RecommendationCache()
    _state["num_users"] = artifacts.gnn_user_embeddings.size(0)
    _state["num_items"] = artifacts.gnn_item_index.index.ntotal
    print("[api] funnel artifacts loaded, ready to serve")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        num_users=_state.get("num_users", 0),
        num_items=_state.get("num_items", 0),
    )


@app.get("/recommend/{user_idx}", response_model=RecommendationResponse)
def recommend(user_idx: int, k: int = 10):
    funnel: RecommendationFunnel = _state["funnel"]
    cache: RecommendationCache = _state["cache"]

    if user_idx < 0 or user_idx >= _state["num_users"]:
        raise HTTPException(status_code=404, detail="unknown user_idx")

    cached = cache.get(user_idx, k)
    if cached is not None:
        return RecommendationResponse(
            user_idx=user_idx,
            items=[RecommendedItem(**item) for item in cached],
            cached=True,
        )

    df = funnel.recommend(user_idx).head(k)
    items = df.to_dict(orient="records")
    cache.set(user_idx, k, items)

    return RecommendationResponse(
        user_idx=user_idx,
        items=[RecommendedItem(**item) for item in items],
        cached=False,
    )
