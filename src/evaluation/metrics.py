"""
Recall@K, NDCG@K, Hit Rate@K — the three metrics referenced throughout the
README's ablation story. All take a single ranked list of recommended item ids
and a set of ground-truth relevant item ids (in leave-one-out eval this is
usually a single held-out item, but the functions support multiple).
"""
import math
from typing import Iterable


def recall_at_k(recommended: Iterable[int], relevant: Iterable[int], k: int) -> float:
    recommended_k = list(recommended)[:k]
    relevant = set(relevant)
    if not relevant:
        return 0.0
    hits = len(set(recommended_k) & relevant)
    return hits / len(relevant)


def hit_rate_at_k(recommended: Iterable[int], relevant: Iterable[int], k: int) -> float:
    recommended_k = set(list(recommended)[:k])
    relevant = set(relevant)
    return 1.0 if recommended_k & relevant else 0.0


def ndcg_at_k(recommended: Iterable[int], relevant: Iterable[int], k: int) -> float:
    recommended_k = list(recommended)[:k]
    relevant = set(relevant)
    if not relevant:
        return 0.0

    dcg = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because rank is 1-indexed and log2(1)=0

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_users(recommendations: dict, ground_truth: dict, k_values: list) -> dict:
    """
    recommendations: {user_idx: [ranked item_idx, ...]}
    ground_truth:    {user_idx: [relevant item_idx, ...]}
    Returns a dict of {metric_name@k: average score across users}.
    """
    results = {}
    for k in k_values:
        recalls, ndcgs, hit_rates = [], [], []
        for user_idx, relevant_items in ground_truth.items():
            recs = recommendations.get(user_idx, [])
            recalls.append(recall_at_k(recs, relevant_items, k))
            ndcgs.append(ndcg_at_k(recs, relevant_items, k))
            hit_rates.append(hit_rate_at_k(recs, relevant_items, k))

        results[f"recall@{k}"] = sum(recalls) / len(recalls) if recalls else 0.0
        results[f"ndcg@{k}"] = sum(ndcgs) / len(ndcgs) if ndcgs else 0.0
        results[f"hit_rate@{k}"] = sum(hit_rates) / len(hit_rates) if hit_rates else 0.0
    return results
