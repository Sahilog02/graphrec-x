from typing import List

from pydantic import BaseModel


class RecommendedItem(BaseModel):
    item_idx: int
    gnn_score: float
    two_tower_score: float
    final_score: float


class RecommendationResponse(BaseModel):
    user_idx: int
    items: List[RecommendedItem]
    cached: bool


class HealthResponse(BaseModel):
    status: str
    num_users: int
    num_items: int
