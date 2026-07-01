"""
Stage 1 model: a heterogeneous GraphSAGE/GAT encoder trained with a link-prediction
objective. We learn ID embeddings for every node type, push them through hetero
message passing, and score (user, item) pairs via dot product. Once trained, item
embeddings get exported to FAISS for fast approximate nearest-neighbor retrieval —
this file only defines the model, not the FAISS export (see src/retrieval/faiss_index.py).
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, GATConv


class HeteroGNNEncoder(nn.Module):
    """Stacks HeteroConv layers over whatever node/edge types are present in the graph."""

    def __init__(self, metadata, hidden_channels: int, out_channels: int,
                 num_layers: int = 2, conv_type: str = "sage", dropout: float = 0.2):
        super().__init__()
        self.dropout = dropout
        node_types, edge_types = metadata

        self.convs = nn.ModuleList()
        for layer in range(num_layers):
            in_ch = hidden_channels
            out_ch = hidden_channels if layer < num_layers - 1 else out_channels
            conv_dict = {}
            for edge_type in edge_types:
                if conv_type == "gat":
                    conv_dict[edge_type] = GATConv((-1, -1), out_ch, add_self_loops=False)
                else:
                    conv_dict[edge_type] = SAGEConv((-1, -1), out_ch)
            self.convs.append(HeteroConv(conv_dict, aggr="sum"))

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict) -> Dict[str, torch.Tensor]:
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, edge_index_dict)
            if i < len(self.convs) - 1:
                x_dict = {k: F.dropout(F.relu(v), p=self.dropout, training=self.training)
                           for k, v in x_dict.items()}
        return x_dict


class LinkPredictionGNN(nn.Module):
    """
    Wraps the encoder with learnable input embeddings per node type and a dot-product
    decoder. embed -> message passing -> score(user_emb, item_emb).
    """

    def __init__(self, num_nodes_dict: Dict[str, int], metadata, hidden_channels: int = 128,
                 out_channels: int = 64, num_layers: int = 2, conv_type: str = "sage",
                 dropout: float = 0.2):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            node_type: nn.Embedding(num_nodes, hidden_channels)
            for node_type, num_nodes in num_nodes_dict.items()
        })
        self.encoder = HeteroGNNEncoder(metadata, hidden_channels, out_channels,
                                         num_layers, conv_type, dropout)

    def encode(self, edge_index_dict) -> Dict[str, torch.Tensor]:
        x_dict = {
            node_type: emb.weight
            for node_type, emb in self.embeddings.items()
        }
        return self.encoder(x_dict, edge_index_dict)

    def decode(self, user_emb: torch.Tensor, item_emb: torch.Tensor,
               user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        return (user_emb[user_idx] * item_emb[item_idx]).sum(dim=-1)

    def forward(self, edge_index_dict, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        z_dict = self.encode(edge_index_dict)
        return self.decode(z_dict["user"], z_dict["item"], user_idx, item_idx)


def sample_negative_items(num_items: int, num_samples: int, device) -> torch.Tensor:
    """Uniform negative sampling. Swap for popularity-based sampling if you want
    a harder ablation later."""
    return torch.randint(0, num_items, (num_samples,), device=device)


def bce_link_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    pos_loss = F.binary_cross_entropy_with_logits(pos_scores, torch.ones_like(pos_scores))
    neg_loss = F.binary_cross_entropy_with_logits(neg_scores, torch.zeros_like(neg_scores))
    return pos_loss + neg_loss
