"""
Stage 2 model: a two-tower retrieval network. Separate towers for users and items
so item embeddings can be precomputed and indexed (same trick as Stage 1, different
signal) while user embeddings are computed on the fly per request. Trained with
in-batch negatives (a standard, cheap contrastive objective: every other item in
the batch is a negative for a given user).

This stage deliberately uses *richer* features than the GNN (recency, popularity,
average rating) so it contributes a complementary signal rather than re-deriving
graph structure.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    """A generic MLP tower: ID embedding concatenated with numeric features -> dense embedding."""

    def __init__(self, num_ids: int, id_embedding_dim: int, num_numeric_features: int,
                 hidden_dim: int, output_dim: int):
        super().__init__()
        self.id_embedding = nn.Embedding(num_ids, id_embedding_dim)
        input_dim = id_embedding_dim + num_numeric_features
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, ids: torch.Tensor, numeric_features: torch.Tensor) -> torch.Tensor:
        id_emb = self.id_embedding(ids)
        x = torch.cat([id_emb, numeric_features], dim=-1)
        out = self.mlp(x)
        return F.normalize(out, p=2, dim=-1)  # unit-norm so dot product == cosine similarity


class TwoTowerModel(nn.Module):
    def __init__(self, num_users: int, num_items: int, num_user_features: int,
                 num_item_features: int, embedding_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.user_tower = Tower(num_users, embedding_dim, num_user_features, hidden_dim, embedding_dim)
        self.item_tower = Tower(num_items, embedding_dim, num_item_features, hidden_dim, embedding_dim)

    def forward(self, user_ids, user_features, item_ids, item_features):
        u = self.user_tower(user_ids, user_features)
        i = self.item_tower(item_ids, item_features)
        return u, i


def in_batch_softmax_loss(user_emb: torch.Tensor, item_emb: torch.Tensor,
                           temperature: float = 0.07) -> torch.Tensor:
    """
    For each user in the batch, the matching item (same row index) is the positive;
    every other item in the batch is a negative. This is the standard in-batch
    sampled-softmax retrieval loss used by Pinterest/YouTube-style two-tower models.
    """
    logits = (user_emb @ item_emb.T) / temperature
    labels = torch.arange(user_emb.size(0), device=user_emb.device)
    return F.cross_entropy(logits, labels)
