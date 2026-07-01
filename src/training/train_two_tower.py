"""
Trains the Stage 2 two-tower model with in-batch negative sampling and logs
to MLflow. Numeric features are intentionally simple (recency, popularity,
rating) — the point of this stage is a *complementary* signal to the GNN,
not a reimplementation of it.

Usage:
    python -m src.training.train_two_tower
    python -m src.training.train_two_tower --config config/fast_config.yaml
"""
import argparse
import os

import mlflow
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.models.two_tower import TwoTowerModel, in_batch_softmax_loss
from src.utils.mlflow_utils import init_mlflow, log_config
from src.utils.seed import set_seed


def build_features(train: pd.DataFrame, item_meta: pd.DataFrame, num_users: int, num_items: int):
    item_popularity = train["item_idx"].value_counts().reindex(range(num_items), fill_value=0)
    item_popularity = (item_popularity / item_popularity.max()).fillna(0)

    item_rating = item_meta.set_index("item_idx")["average_rating"].reindex(range(num_items)).fillna(0)
    item_rating = item_rating / 5.0

    user_activity = train["user_idx"].value_counts().reindex(range(num_users), fill_value=0)
    user_activity = (user_activity / user_activity.max()).fillna(0)

    item_features = torch.tensor(
        pd.concat([item_popularity, item_rating], axis=1).to_numpy(), dtype=torch.float
    )
    user_features = torch.tensor(user_activity.to_numpy(), dtype=torch.float).unsqueeze(-1)
    return user_features, item_features


def main(cfg: dict):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed_dir = cfg["paths"]["processed_dir"]

    train = pd.read_parquet(os.path.join(processed_dir, "train.parquet"))
    item_meta = pd.read_parquet(os.path.join(processed_dir, "item_metadata.parquet"))

    num_users = int(train["user_idx"].max()) + 1
    num_items = int(item_meta["item_idx"].max()) + 1

    user_feat_table, item_feat_table = build_features(train, item_meta, num_users, num_items)
    user_feat_table, item_feat_table = user_feat_table.to(device), item_feat_table.to(device)

    user_ids = torch.tensor(train["user_idx"].values, dtype=torch.long)
    item_ids = torch.tensor(train["item_idx"].values, dtype=torch.long)
    dataset = TensorDataset(user_ids, item_ids)
    loader = DataLoader(dataset, batch_size=cfg["two_tower"]["batch_size"], shuffle=True, drop_last=True)

    model = TwoTowerModel(
        num_users=num_users,
        num_items=num_items,
        num_user_features=user_feat_table.size(1),
        num_item_features=item_feat_table.size(1),
        embedding_dim=cfg["two_tower"]["embedding_dim"],
        hidden_dim=cfg["two_tower"]["hidden_dim"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["two_tower"]["lr"])

    init_mlflow("graphrec-x-stage2-two-tower")
    with mlflow.start_run(run_name="two_tower"):
        log_config(cfg["two_tower"])
        for epoch in range(1, cfg["two_tower"]["epochs"] + 1):
            model.train()
            total_loss = 0.0
            for batch_user_ids, batch_item_ids in loader:
                batch_user_ids, batch_item_ids = batch_user_ids.to(device), batch_item_ids.to(device)
                optimizer.zero_grad()

                u_emb, i_emb = model(
                    batch_user_ids, user_feat_table[batch_user_ids],
                    batch_item_ids, item_feat_table[batch_item_ids],
                )
                loss = in_batch_softmax_loss(u_emb, i_emb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            print(f"[train_two_tower] epoch {epoch:02d}  loss={avg_loss:.4f}")

        # Export full item embedding table for FAISS reranking + all user embeddings.
        model.eval()
        with torch.no_grad():
            all_user_ids = torch.arange(num_users, device=device)
            all_item_ids = torch.arange(num_items, device=device)
            user_embeddings = model.user_tower(all_user_ids, user_feat_table)
            item_embeddings = model.item_tower(all_item_ids, item_feat_table)

        artifacts_dir = cfg["paths"]["artifacts_dir"]
        os.makedirs(artifacts_dir, exist_ok=True)
        user_path = os.path.join(artifacts_dir, "two_tower_user_embeddings.pt")
        item_path = os.path.join(artifacts_dir, "two_tower_item_embeddings.pt")
        torch.save(user_embeddings.cpu(), user_path)
        torch.save(item_embeddings.cpu(), item_path)
        torch.save(model.state_dict(), os.path.join(artifacts_dir, "two_tower_model.pt"))
        mlflow.log_artifact(user_path)
        mlflow.log_artifact(item_path)
        print(f"[train_two_tower] saved embeddings -> {user_path}, {item_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg)
