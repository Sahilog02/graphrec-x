"""
Thin wrapper around FAISS so the rest of the codebase never touches the FAISS
API directly. Uses IndexFlatIP (exact inner-product search) by default since
item counts here are small enough (hundreds of thousands) that exact search is
still fast; swap in IndexIVFFlat or HNSW if you scale to millions of items.
"""
import os

import faiss
import numpy as np
import torch


class FAISSIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.id_map: np.ndarray | None = None  # maps FAISS internal idx -> item_idx

    def build(self, embeddings: torch.Tensor, item_ids: np.ndarray) -> None:
        vectors = embeddings.detach().cpu().numpy().astype("float32")
        faiss.normalize_L2(vectors)  # inner product on normalized vectors == cosine similarity
        self.index.add(vectors)
        self.id_map = item_ids

    def search(self, query_embedding: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns (item_ids, scores) for the top-k nearest items to a single query vector."""
        query = query_embedding.detach().cpu().numpy().astype("float32").reshape(1, -1)
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, k)
        item_ids = self.id_map[indices[0]]
        return item_ids, scores[0]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, path)
        np.save(path + ".idmap.npy", self.id_map)

    def load(self, path: str) -> "FAISSIndex":
        self.index = faiss.read_index(path)
        self.id_map = np.load(path + ".idmap.npy")
        return self
