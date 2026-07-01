"""
Trains the Stage 1 heterogeneous GNN with a link-prediction objective, logs every
run to MLflow, and exports final user/item embeddings (used downstream by FAISS).

Usage:
    python -m src.training.train_gnn
    python -m src.training.train_gnn --homogeneous   # ablation: no category/brand nodes
"""
import argparse
import os

import mlflow
import torch
import yaml
from sklearn.metrics import roc_auc_score

from src.models.gnn import LinkPredictionGNN, sample_negative_items, bce_link_loss
from src.utils.mlflow_utils import init_mlflow, log_config
from src.utils.seed import set_seed


def split_edges(edge_index: torch.Tensor, val_ratio: float = 0.05):
    num_edges = edge_index.size(1)
    perm = torch.randperm(num_edges)
    num_val = int(num_edges * val_ratio)
    val_idx, train_idx = perm[:num_val], perm[num_val:]
    return edge_index[:, train_idx], edge_index[:, val_idx]


def evaluate(model, edge_index_dict, val_edge_index, num_items, device):
    model.eval()
    with torch.no_grad():
        z_dict = model.encode(edge_index_dict)
        pos_scores = model.decode(z_dict["user"], z_dict["item"], val_edge_index[0], val_edge_index[1])
        neg_items = sample_negative_items(num_items, val_edge_index.size(1), device)
        neg_scores = model.decode(z_dict["user"], z_dict["item"], val_edge_index[0], neg_items)

        scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
        labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)]).cpu().numpy()
        return roc_auc_score(labels, scores)


def main(cfg: dict, homogeneous: bool = False):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graph_name = "graph_homogeneous.pt" if homogeneous else "graph.pt"
    graph = torch.load(os.path.join(cfg["paths"]["processed_dir"], graph_name), weights_only=False)
    graph = graph.to(device)

    num_nodes_dict = {nt: graph[nt].num_nodes for nt in graph.node_types}
    edge_index_dict = {et: graph[et].edge_index for et in graph.edge_types}

    train_edges, val_edges = split_edges(graph["user", "interacts", "item"].edge_index)

    model = LinkPredictionGNN(
        num_nodes_dict=num_nodes_dict,
        metadata=graph.metadata(),
        hidden_channels=cfg["gnn"]["hidden_channels"],
        out_channels=cfg["gnn"]["out_channels"],
        num_layers=cfg["gnn"]["num_layers"],
        conv_type=cfg["gnn"]["conv_type"],
        dropout=cfg["gnn"]["dropout"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["gnn"]["lr"])

    run_name = "gnn_homogeneous" if homogeneous else "gnn_heterogeneous"
    init_mlflow("graphrec-x-stage1-gnn")
    with mlflow.start_run(run_name=run_name):
        log_config(cfg["gnn"])
        mlflow.log_param("homogeneous", homogeneous)

        num_items = num_nodes_dict["item"]
        for epoch in range(1, cfg["gnn"]["epochs"] + 1):
            model.train()
            optimizer.zero_grad()

            z_dict = model.encode(edge_index_dict)
            pos_scores = model.decode(z_dict["user"], z_dict["item"], train_edges[0], train_edges[1])
            neg_items = sample_negative_items(num_items, train_edges.size(1), device)
            neg_scores = model.decode(z_dict["user"], z_dict["item"], train_edges[0], neg_items)

            loss = bce_link_loss(pos_scores, neg_scores)
            loss.backward()
            optimizer.step()

            val_auc = evaluate(model, edge_index_dict, val_edges, num_items, device)
            mlflow.log_metric("train_loss", loss.item(), step=epoch)
            mlflow.log_metric("val_auc", val_auc, step=epoch)
            print(f"[train_gnn] epoch {epoch:02d}  loss={loss.item():.4f}  val_auc={val_auc:.4f}")

        # Export final embeddings for FAISS / downstream stages.
        model.eval()
        with torch.no_grad():
            z_dict = model.encode(edge_index_dict)

        artifacts_dir = cfg["paths"]["artifacts_dir"]
        os.makedirs(artifacts_dir, exist_ok=True)
        suffix = "_homogeneous" if homogeneous else ""
        user_emb_path = os.path.join(artifacts_dir, f"gnn_user_embeddings{suffix}.pt")
        item_emb_path = os.path.join(artifacts_dir, f"gnn_item_embeddings{suffix}.pt")
        torch.save(z_dict["user"].cpu(), user_emb_path)
        torch.save(z_dict["item"].cpu(), item_emb_path)
        mlflow.log_artifact(user_emb_path)
        mlflow.log_artifact(item_emb_path)
        print(f"[train_gnn] saved embeddings -> {user_emb_path}, {item_emb_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--homogeneous", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    main(cfg, homogeneous=args.homogeneous)
