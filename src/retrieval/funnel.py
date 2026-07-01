"""
The single object that ties all three stages together. Used both offline
(evaluation/ablation.py) and online (api/main.py) so there's exactly one
implementation of "how a recommendation gets made" in the whole project.

Stage 1 (recall):    FAISS ANN search over GNN item embeddings -> top stage1_k
Stage 2 (precision):  two-tower dot product rerank             -> top stage2_k
Stage 3 (ordering):   LightGBM reranker                        -> top final_k
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.models.ranker import LightGBMRanker, FEATURE_COLUMNS
from src.retrieval.faiss_index import FAISSIndex


@dataclass
class FunnelArtifacts:
    gnn_user_embeddings: torch.Tensor
    gnn_item_index: FAISSIndex
    two_tower_user_embeddings: torch.Tensor
    two_tower_item_embeddings: torch.Tensor
    item_popularity: pd.Series
    item_avg_rating: pd.Series
    user_recency: pd.Series
    user_total_interactions: pd.Series
    ranker: LightGBMRanker | None = None


def load_artifacts(artifacts_dir: str, processed_dir: str, homogeneous: bool = False) -> FunnelArtifacts:
    suffix = "_homogeneous" if homogeneous else ""

    gnn_user_emb = torch.load(os.path.join(artifacts_dir, f"gnn_user_embeddings{suffix}.pt"))
    gnn_item_emb = torch.load(os.path.join(artifacts_dir, f"gnn_item_embeddings{suffix}.pt"))

    gnn_index = FAISSIndex(dim=gnn_item_emb.size(1))
    gnn_index.build(gnn_item_emb, np.arange(gnn_item_emb.size(0)))

    tt_user_emb = torch.load(os.path.join(artifacts_dir, "two_tower_user_embeddings.pt"))
    tt_item_emb = torch.load(os.path.join(artifacts_dir, "two_tower_item_embeddings.pt"))

    train = pd.read_parquet(os.path.join(processed_dir, "train.parquet"))
    item_meta = pd.read_parquet(os.path.join(processed_dir, "item_metadata.parquet"))

    item_popularity = train["item_idx"].value_counts()
    item_avg_rating = item_meta.set_index("item_idx")["average_rating"]
    user_last_ts = train.groupby("user_idx")["timestamp"].max()
    now = train["timestamp"].max()
    user_recency = (now - user_last_ts) / (1000 * 60 * 60 * 24)  # ms -> days
    user_total_interactions = train["user_idx"].value_counts()

    ranker = None
    ranker_path = os.path.join(artifacts_dir, "lightgbm_ranker.txt")
    if os.path.exists(ranker_path):
        ranker = LightGBMRanker().load(ranker_path)

    return FunnelArtifacts(
        gnn_user_embeddings=gnn_user_emb,
        gnn_item_index=gnn_index,
        two_tower_user_embeddings=tt_user_emb,
        two_tower_item_embeddings=tt_item_emb,
        item_popularity=item_popularity,
        item_avg_rating=item_avg_rating,
        user_recency=user_recency,
        user_total_interactions=user_total_interactions,
        ranker=ranker,
    )


class RecommendationFunnel:
    def __init__(self, artifacts: FunnelArtifacts, stage1_k: int = 500,
                 stage2_k: int = 100, final_k: int = 10):
        self.a = artifacts
        self.stage1_k = stage1_k
        self.stage2_k = stage2_k
        self.final_k = final_k

    def stage1_candidate_generation(self, user_idx: int) -> tuple[np.ndarray, np.ndarray]:
        user_emb = self.a.gnn_user_embeddings[user_idx]
        return self.a.gnn_item_index.search(user_emb, self.stage1_k)

    def stage2_retrieval_rerank(self, user_idx: int, candidate_item_ids: np.ndarray) -> pd.DataFrame:
        user_emb = self.a.two_tower_user_embeddings[user_idx]
        item_embs = self.a.two_tower_item_embeddings[candidate_item_ids]
        scores = (item_embs @ user_emb).numpy()
        df = pd.DataFrame({"item_idx": candidate_item_ids, "two_tower_score": scores})
        return df.sort_values("two_tower_score", ascending=False).head(self.stage2_k)

    def stage3_ranking(self, user_idx: int, candidates: pd.DataFrame,
                        gnn_scores: dict) -> pd.DataFrame:
        candidates = candidates.copy()
        candidates["user_idx"] = user_idx
        candidates["gnn_score"] = candidates["item_idx"].map(
            lambda i: gnn_scores.get((user_idx, i), 0.0)
        )
        candidates["item_popularity"] = candidates["item_idx"].map(self.a.item_popularity).fillna(0)
        candidates["item_avg_rating"] = candidates["item_idx"].map(self.a.item_avg_rating).fillna(0)
        candidates["days_since_last_user_interaction"] = self.a.user_recency.get(user_idx, 9999)
        candidates["user_total_interactions"] = self.a.user_total_interactions.get(user_idx, 0)

        if self.a.ranker is not None:
            candidates["final_score"] = self.a.ranker.predict(candidates[FEATURE_COLUMNS])
        else:
            # Fallback if Stage 3 hasn't been trained yet: just use Stage 2's score.
            candidates["final_score"] = candidates["two_tower_score"]

        return candidates.sort_values("final_score", ascending=False).head(self.final_k)

    def recommend(self, user_idx: int) -> pd.DataFrame:
        candidate_ids, gnn_raw_scores = self.stage1_candidate_generation(user_idx)
        gnn_scores = {(user_idx, int(i)): float(s) for i, s in zip(candidate_ids, gnn_raw_scores)}

        stage2_df = self.stage2_retrieval_rerank(user_idx, candidate_ids)
        final_df = self.stage3_ranking(user_idx, stage2_df, gnn_scores)
        return final_df[["item_idx", "gnn_score", "two_tower_score", "final_score"]]
