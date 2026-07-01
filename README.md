# GraphRec-X

A production-style, three-stage recommendation funnel built on a **heterogeneous graph neural network**, mirroring how systems like Pinterest, Alibaba, and LinkedIn actually serve recommendations at scale: cheap-and-broad candidate generation → mid-cost retrieval → expensive-but-precise ranking — instead of one model trying to do everything.

```
                    ┌─────────────────────────────────────────────┐
                    │         Heterogeneous Graph                 │
                    │   user ── interacts ──> item                │
                    │   item ── has_category ──> category         │
                    │   item ── has_brand ──> brand                │
                    └───────────────────┬───────────────────────────┘
                                         │
                    ┌────────────────────▼────────────────────┐
                    │ Stage 1 — GraphSAGE/GAT + FAISS          │
                    │ link prediction → ANN search             │
                    │ millions of items → top 500              │
                    └────────────────────┬────────────────────┘
                                         │
                    ┌────────────────────▼────────────────────┐
                    │ Stage 2 — Two-Tower Retrieval             │
                    │ user tower · item tower, dot product      │
                    │ 500 → top 100                             │
                    └────────────────────┬────────────────────┘
                                         │
                    ┌────────────────────▼────────────────────┐
                    │ Stage 3 — LightGBM Ranker                 │
                    │ feature-engineered LambdaMART             │
                    │ 100 → final top 10                        │
                    └────────────────────┬────────────────────┘
                                         │
                    ┌────────────────────▼────────────────────┐
                    │ FastAPI + Redis cache + Docker Compose    │
                    │ MLflow tracking · Locust load testing     │
                    └───────────────────────────────────────────┘
```

**Mental model:** the graph tells you *who's connected to what*, the two-tower model tells you *how relevant they are*, and the GBDT tells you *the exact order to show them in* — all stitched behind an API that behaves like a real product, not a script.

## Folder structure

```
graphrec-x/
├── config/config.yaml          # every hyperparameter and path lives here
├── data/
│   ├── raw/                    # downloaded parquet (gitignored)
│   └── processed/              # cleaned splits, graph.pt, trained artifacts
├── src/
│   ├── data/                   # download.py, preprocess.py, build_graph.py
│   ├── models/                 # gnn.py, two_tower.py, ranker.py — model definitions only
│   ├── training/                # train_gnn.py, train_two_tower.py, train_ranker.py
│   ├── retrieval/               # faiss_index.py, funnel.py — the orchestration layer
│   ├── evaluation/              # metrics.py, ablation.py
│   └── utils/                   # seed.py, mlflow_utils.py
├── api/                         # FastAPI service: main.py, schemas.py, cache.py
├── load_testing/locustfile.py
├── scripts/run_pipeline.sh      # runs everything end to end in order
├── tests/
├── docker-compose.yml           # api + redis + mlflow
└── Dockerfile
```

## Why these specific design choices

- **Heterogeneous graph, not a flat matrix**: users, items, categories, and brands are separate node types, so the GNN can reach an item the user never touched via "same category as something you bought" — this is what gives cold-start items a chance at all, which matrix factorization can't do.
- **Three stages, three different objectives**: Stage 1 optimizes for recall (don't miss anything plausible), Stage 2 adds richer features for a second opinion, Stage 3 optimizes for precision on a small set where it's affordable to be expensive. Using one model for all three would mean compromising on both speed and accuracy.
- **LightGBM for final ranking, not a deep net**: at ~100 candidates per user, GBDTs on tabular features are faster, more interpretable, and competitive with deep rerankers — which is exactly why real ranking systems still use them at this stage.
- **Redis + FastAPI + Docker**: the project isn't "done" when training finishes; it's done when a cold request for a user comes back in milliseconds, which is the actual bar a recommendation system has to clear.

## Setup

```bash
git clone <your-repo>
cd graphrec-x
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

PyTorch Geometric note: `torch-geometric` itself installs via pip, but its optional accelerators (`torch-scatter`, `torch-sparse`) need a wheel matching your exact torch + CUDA build. If you hit import errors, follow the official install matrix at https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html — the project runs fine without them, just slightly slower.

## Running the full pipeline

```bash
bash scripts/run_pipeline.sh All_Beauty
```

This runs, in order: download → preprocess → build graph (hetero + homogeneous for the ablation) → train Stage 1 GNN → train Stage 2 two-tower → train Stage 3 ranker → run ablations. Swap `All_Beauty` for any other Amazon Reviews 2023 category (e.g. `Electronics`, `Toys_and_Games`) once you've confirmed the pipeline works end to end on the small one — start small, the full categories are tens of millions of rows.

Or run each stage individually (useful while iterating):

```bash
python -m src.data.download --category All_Beauty
python -m src.data.preprocess --category All_Beauty
python -m src.data.build_graph
python -m src.training.train_gnn
python -m src.training.train_two_tower
python -m src.training.train_ranker
python -m src.evaluation.ablation
```

## Getting real numbers fast (do this first)

Before committing to a long run, validate the whole pipeline and get **real**, if rough, metrics in well under an hour on a free Colab/Kaggle GPU:

```bash
bash scripts/run_pipeline_fast.sh All_Beauty
```

This uses `config/fast_config.yaml` — fewer epochs, smaller hidden dims, a capped candidate pool — so every stage trains in minutes instead of tens of minutes. It produces a real `data/processed/artifacts/ablation_results.csv` you can pull your first CV numbers from. Once you've confirmed everything works, rerun with `config/config.yaml` (and optionally a bigger category) for the numbers you actually report.

Every training/eval script accepts `--config`, so you can mix and match:

```bash
python -m src.training.train_gnn --config config/fast_config.yaml
```

## Serving it

```bash
docker compose up --build
# or locally without Docker:
uvicorn api.main:app --reload --port 8000
```

```bash
curl http://localhost:8000/recommend/42?k=10
curl http://localhost:8000/health
```

## Load testing

```bash
locust -f load_testing/locustfile.py --host http://localhost:8000 \
    --users 50 --spawn-rate 5 --run-time 1m --headless
```

This is what produces the p50/p95/p99 latency numbers worth putting in your README's results section and on your resume.

## Experiment tracking

```bash
mlflow ui   # or docker compose's mlflow service at http://localhost:5000
```

Every training run (GNN, two-tower, ranker, ablations) logs params, metrics, and artifacts automatically — no manual notebook bookkeeping.

## Tests

```bash
pytest tests/
```

## Results (fill in after your first full run)

| Configuration | Recall@10 | NDCG@10 | Hit Rate@10 |
|---|---|---|---|
| GNN-only retrieval | | | |
| + Two-Tower rerank (no GBDT) | | | |
| Full funnel (+ LightGBM) | | | |
| Homogeneous graph (no category/brand) | | | |

| Latency (Locust, 50 concurrent users) | p50 | p95 | p99 |
|---|---|---|---|
| `/recommend` (cache miss) | | | |
| `/recommend` (cache hit) | | | |

## Roadmap / extensions

- Swap uniform negative sampling for popularity-weighted negatives in Stage 1
- Add a Neo4j-backed graph store for inspectability (docker-compose has a slot for it)
- Multi-interest user towers (more than one embedding per user) in Stage 2
- Online learning / incremental graph updates instead of full retraining
