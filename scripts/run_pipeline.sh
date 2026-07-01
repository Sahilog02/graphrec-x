#!/usr/bin/env bash
# Runs the full GraphRec-X pipeline end to end, in order.
# Usage: bash scripts/run_pipeline.sh [category]
set -e

CATEGORY="${1:-All_Beauty}"

echo "=== [1/7] Downloading data (category=$CATEGORY) ==="
python -m src.data.download --category "$CATEGORY"

echo "=== [2/7] Preprocessing + temporal split ==="
python -m src.data.preprocess --category "$CATEGORY"

echo "=== [3/7] Building heterogeneous graph ==="
python -m src.data.build_graph
python -m src.data.build_graph --homogeneous   # for the ablation later

echo "=== [4/7] Training Stage 1 GNN (heterogeneous + homogeneous) ==="
python -m src.training.train_gnn
python -m src.training.train_gnn --homogeneous

echo "=== [5/7] Training Stage 2 two-tower retrieval model ==="
python -m src.training.train_two_tower

echo "=== [6/7] Training Stage 3 LightGBM ranker ==="
python -m src.training.train_ranker

echo "=== [7/7] Running ablations ==="
python -m src.evaluation.ablation

echo "Pipeline complete. Artifacts are in data/processed/artifacts/"
echo "Start the API with: uvicorn api.main:app --reload"
