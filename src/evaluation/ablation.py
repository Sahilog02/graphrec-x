"""
Runs the ablation comparisons referenced in the README:
  1. GNN-only retrieval vs full 3-stage funnel
  2. Heterogeneous graph (with category/brand nodes) vs homogeneous graph
  3. With vs without the LightGBM reranker (Stage 3)

Produces a single comparison table logged to MLflow and printed to stdout —
this table is the evidence for "here's the lift each component gave me."

Usage:
    python -m src.evaluation.ablation
    python -m src.evaluation.ablation --config config/fast_config.yaml
"""
import argparse
import os

import mlflow
import pandas as pd
import yaml

from src.evaluation.metrics import evaluate_users
from src.retrieval.faiss_index import FAISSIndex
from src.retrieval.funnel import RecommendationFunnel, load_artifacts
from src.utils.mlflow_utils import init_mlflow


def gnn_only_recommendations(funnel: RecommendationFunnel, user_ids, k: int):
    recs = {}
    for u in user_ids:
        item_ids, _ = funnel.stage1_candidate_generation(u)
        recs[u] = item_ids[:k].tolist()
    return recs


def full_funnel_recommendations(funnel: RecommendationFunnel, user_ids):
    return {u: funnel.recommend(u)["item_idx"].tolist() for u in user_ids}


def no_ranker_recommendations(funnel: RecommendationFunnel, user_ids):
    """Stage 1 + Stage 2 only — skip the LightGBM reorder."""
    recs = {}
    for u in user_ids:
        candidate_ids, _ = funnel.stage1_candidate_generation(u)
        stage2_df = funnel.stage2_retrieval_rerank(u, candidate_ids)
        recs[u] = stage2_df.head(funnel.final_k)["item_idx"].tolist()
    return recs


def main(cfg: dict, sample_users: int = 500):
    processed_dir = cfg["paths"]["processed_dir"]
    artifacts_dir = cfg["paths"]["artifacts_dir"]
    k_values = cfg["evaluation"]["k_values"]
    final_k = cfg["funnel"]["final_k"]

    test = pd.read_parquet(os.path.join(processed_dir, "test.parquet"))
    ground_truth = test.groupby("user_idx")["item_idx"].apply(list).to_dict()
    user_ids = list(ground_truth.keys())[:sample_users]

    artifacts = load_artifacts(artifacts_dir, processed_dir)
    funnel = RecommendationFunnel(artifacts, cfg["funnel"]["stage1_k"],
                                   cfg["funnel"]["stage2_k"], final_k)

    results = {}

    print("[ablation] running GNN-only ...")
    results["gnn_only"] = evaluate_users(
        gnn_only_recommendations(funnel, user_ids, final_k), ground_truth, k_values
    )

    print("[ablation] running Stage1+Stage2 (no ranker) ...")
    results["no_ranker"] = evaluate_users(
        no_ranker_recommendations(funnel, user_ids), ground_truth, k_values
    )

    print("[ablation] running full funnel ...")
    results["full_funnel"] = evaluate_users(
        full_funnel_recommendations(funnel, user_ids), ground_truth, k_values
    )

    if os.path.exists(os.path.join(artifacts_dir, "gnn_item_embeddings_homogeneous.pt")):
        print("[ablation] running homogeneous-graph GNN-only ...")
        homo_artifacts = load_artifacts(artifacts_dir, processed_dir, homogeneous=True)
        homo_funnel = RecommendationFunnel(homo_artifacts, cfg["funnel"]["stage1_k"],
                                            cfg["funnel"]["stage2_k"], final_k)
        results["homogeneous_gnn_only"] = evaluate_users(
            gnn_only_recommendations(homo_funnel, user_ids, final_k), ground_truth, k_values
        )

    table = pd.DataFrame(results).T
    print("\n[ablation] results:\n", table)

    init_mlflow("graphrec-x-ablations")
    with mlflow.start_run(run_name="ablation_comparison"):
        for config_name, metrics in results.items():
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{config_name}_{metric_name}", value)

    out_path = os.path.join(artifacts_dir, "ablation_results.csv")
    table.to_csv(out_path)
    print(f"[ablation] saved -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--sample_users", type=int, default=500)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg, sample_users=args.sample_users)
