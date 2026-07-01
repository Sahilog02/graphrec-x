"""
Builds the heterogeneous graph the entire project hinges on.

Node types : user, item, category, brand
Edge types : (user, interacts, item) + reverse
             (item, has_category, category) + reverse
             (item, has_brand, brand) + reverse

Why reverse edges: PyG message passing is directional. Without reverse edges,
information could flow user -> item but never item -> user, which would break
the link-prediction objective in Stage 1.

Usage:
    python -m src.data.build_graph
"""
import argparse
import os

import pandas as pd
import torch
import yaml
from torch_geometric.data import HeteroData


def build_graph(processed_dir: str, use_categories: bool, use_brands: bool) -> HeteroData:
    train = pd.read_parquet(os.path.join(processed_dir, "train.parquet"))
    item_meta = pd.read_parquet(os.path.join(processed_dir, "item_metadata.parquet"))

    num_users = int(train["user_idx"].max()) + 1
    num_items = int(item_meta["item_idx"].max()) + 1

    data = HeteroData()

    # Node counts only — we let the GNN learn embeddings from scratch via
    # nn.Embedding rather than hand-engineering input features for users/items.
    data["user"].num_nodes = num_users
    data["item"].num_nodes = num_items

    user_idx = torch.tensor(train["user_idx"].values, dtype=torch.long)
    item_idx = torch.tensor(train["item_idx"].values, dtype=torch.long)
    data["user", "interacts", "item"].edge_index = torch.stack([user_idx, item_idx])
    data["item", "rev_interacts", "user"].edge_index = torch.stack([item_idx, user_idx])

    if use_categories:
        num_categories = int(item_meta["category_idx"].max()) + 1
        data["category"].num_nodes = num_categories
        i_idx = torch.tensor(item_meta["item_idx"].values, dtype=torch.long)
        c_idx = torch.tensor(item_meta["category_idx"].values, dtype=torch.long)
        data["item", "has_category", "category"].edge_index = torch.stack([i_idx, c_idx])
        data["category", "rev_has_category", "item"].edge_index = torch.stack([c_idx, i_idx])

    if use_brands:
        num_brands = int(item_meta["brand_idx"].max()) + 1
        data["brand"].num_nodes = num_brands
        i_idx = torch.tensor(item_meta["item_idx"].values, dtype=torch.long)
        b_idx = torch.tensor(item_meta["brand_idx"].values, dtype=torch.long)
        data["item", "has_brand", "brand"].edge_index = torch.stack([i_idx, b_idx])
        data["brand", "rev_has_brand", "item"].edge_index = torch.stack([b_idx, i_idx])

    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--homogeneous", action="store_true",
                         help="Build a graph without category/brand nodes (used for ablations).")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    use_cat = cfg["graph"]["use_categories"] and not args.homogeneous
    use_brand = cfg["graph"]["use_brands"] and not args.homogeneous

    graph = build_graph(cfg["paths"]["processed_dir"], use_cat, use_brand)
    print(graph)

    out_name = "graph_homogeneous.pt" if args.homogeneous else "graph.pt"
    out_path = os.path.join(cfg["paths"]["processed_dir"], out_name)
    torch.save(graph, out_path)
    print(f"[build_graph] saved -> {out_path}")
