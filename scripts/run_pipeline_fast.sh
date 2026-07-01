#!/usr/bin/env bash
# Same pipeline as run_pipeline.sh, but using config/fast_config.yaml so you get
# REAL Recall@K/NDCG@K/Hit Rate@K numbers in well under an hour. Run this first,
# confirm everything works and look at the metrics, THEN run the full pipeline
# (or this script with a bigger category + config.yaml) for your final reported numbers.
#
# Usage: bash scripts/run_pipeline_fast.sh [category]
set -e

CATEGORY="${1:-All_Beauty}"
CONFIG="config/fast_config.yaml"

echo "=== [1/7] Downloading data (category=$CATEGORY) ==="
python -m src.data.download --category "$CATEGORY"

echo "=== [2/7] Preprocessing + temporal split (fast config) ==="
python -m src.data.preprocess --category "$CATEGORY" --config "$CONFIG"

echo "=== [3/7] Building heterogeneous graph (fast config) ==="
python -m src.data.build_graph --config "$CONFIG"
python -m src.data.build_graph --config "$CONFIG" --homogeneous

echo "=== [4/7] Training Stage 1 GNN (fast config) ==="
python -m src.training.train_gnn --config "$CONFIG"
python -m src.training.train_gnn --config "$CONFIG" --homogeneous

echo "=== [5/7] Training Stage 2 two-tower retrieval model (fast config) ==="
python -m src.training.train_two_tower --config "$CONFIG"

echo "=== [6/7] Training Stage 3 LightGBM ranker (fast config) ==="
python -m src.training.train_ranker --config "$CONFIG"

echo "=== [7/7] Running ablations (fast config, 200 users) ==="
python -m src.evaluation.ablation --config "$CONFIG" --sample_users 200

echo ""
echo "Done. Check data/processed/artifacts/ablation_results.csv for real numbers,"
echo "or run 'mlflow ui' to browse everything that got logged."
echo "Happy with the pipeline? Rerun with config/config.yaml (and a bigger category)"
echo "for your final reported results."
