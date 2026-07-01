"""
Trains the Stage 3 LightGBM ranker. For each user, takes the held-out
(val/test) interaction as the positive label and samples negatives from the
Stage 2 candidate set, builds the feature table from src/models/ranker.py,
and fits a lambdarank model. Logs feature importance + NDCG to MLflow so the
ablation story ("does the GBDT reranker actually help?") has real numbers.

Usage:
    python -m src.training.train_ranker
    python -m src.training.train_ranker --config config/fast_config.yaml
"""
import argparse
import os
import random

import mlflow
import pandas as pd
import yaml

from src.evaluation.metrics import evaluate_users
from src.models.ranker import LightGBMRanker
from src.retrieval.funnel import RecommendationFunnel, load_artifacts
from src.utils.mlflow_utils import init_mlflow, log_config
from src.utils.seed import set_seed


def build_training_rows(funnel: RecommendationFunnel, interactions: pd.DataFrame,
                         num_negatives: int = 20) -> pd.DataFrame:
    """For each (user, positive_item) row, run stage 1+2 to get candidates,
    label the true held-out item as 1 and a sample of the rest as 0."""
    rows = []
    for user_idx, positive_item in zip(interactions["user_idx"], interactions["item_idx"]):
        candidate_ids, gnn_scores_arr = funnel.stage1_candidate_generation(int(user_idx))
        gnn_scores = {(int(user_idx), int(i)): float(s) for i, s in zip(candidate_ids, gnn_scores_arr)}
        stage2_df = funnel.stage2_retrieval_rerank(int(user_idx), candidate_ids)

        candidates = stage2_df["item_idx"].tolist()
        negatives = [c for c in candidates if c != positive_item]
        negatives = random.sample(negatives, min(num_negatives, len(negatives)))

        for item_idx in [positive_item] + negatives:
            rows.append({
                "user_idx": int(user_idx),
                "item_idx": int(item_idx),
                "label": 1 if item_idx == positive_item else 0,
                "gnn_score": gnn_scores.get((int(user_idx), int(item_idx)), 0.0),
            })
    df = pd.DataFrame(rows)

    df["two_tower_score"] = df.apply(
        lambda r: float(
            funnel.a.two_tower_item_embeddings[r.item_idx] @ funnel.a.two_tower_user_embeddings[r.user_idx]
        ), axis=1,
    )
    df["item_popularity"] = df["item_idx"].map(funnel.a.item_popularity).fillna(0)
    df["item_avg_rating"] = df["item_idx"].map(funnel.a.item_avg_rating).fillna(0)
    df["days_since_last_user_interaction"] = df["user_idx"].map(funnel.a.user_recency).fillna(9999)
    df["user_total_interactions"] = df["user_idx"].map(funnel.a.user_total_interactions).fillna(0)
    return df


def main(cfg: dict):
    set_seed(42)
    processed_dir = cfg["paths"]["processed_dir"]
    artifacts_dir = cfg["paths"]["artifacts_dir"]

    artifacts = load_artifacts(artifacts_dir, processed_dir)
    funnel = RecommendationFunnel(
        artifacts,
        stage1_k=cfg["funnel"]["stage1_k"],
        stage2_k=cfg["funnel"]["stage2_k"],
        final_k=cfg["funnel"]["final_k"],
    )

    val = pd.read_parquet(os.path.join(processed_dir, "val.parquet"))
    test = pd.read_parquet(os.path.join(processed_dir, "test.parquet"))

    print(f"[train_ranker] building training rows from {len(val):,} val interactions ...")
    train_rows = build_training_rows(funnel, val)
    print(f"[train_ranker] building eval rows from {len(test):,} test interactions ...")
    eval_rows = build_training_rows(funnel, test)

    init_mlflow("graphrec-x-stage3-ranker")
    with mlflow.start_run(run_name="lightgbm_ranker"):
        log_config(cfg["ranker"])

        ranker = LightGBMRanker(**cfg["ranker"])
        ranker.fit(train_rows, eval_rows)

        importance = ranker.feature_importance()
        for feat, score in importance.items():
            mlflow.log_metric(f"importance_{feat}", float(score))
        print("[train_ranker] feature importance:\n", importance)

        ranker.save(os.path.join(artifacts_dir, "lightgbm_ranker.txt"))

        # End-to-end funnel eval with the trained ranker plugged in.
        artifacts.ranker = ranker
        ground_truth = test.groupby("user_idx")["item_idx"].apply(list).to_dict()
        recommendations = {
            int(u): funnel.recommend(int(u))["item_idx"].tolist()
            for u in list(ground_truth.keys())[:500]  # cap for fast iteration; raise for final numbers
        }
        metrics = evaluate_users(recommendations, ground_truth, cfg["evaluation"]["k_values"])
        for name, value in metrics.items():
            mlflow.log_metric(f"funnel_{name}", value)
        print("[train_ranker] full-funnel metrics:", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg)
