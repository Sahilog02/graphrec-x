from src.evaluation.metrics import recall_at_k, ndcg_at_k, hit_rate_at_k, evaluate_users


def test_recall_at_k_perfect_match():
    assert recall_at_k([1, 2, 3], [1], 3) == 1.0


def test_recall_at_k_no_match():
    assert recall_at_k([4, 5, 6], [1], 3) == 0.0


def test_hit_rate_at_k():
    assert hit_rate_at_k([1, 2, 3], [3, 9], 3) == 1.0
    assert hit_rate_at_k([1, 2, 3], [9], 3) == 0.0


def test_ndcg_at_k_rewards_earlier_rank():
    # relevant item in position 1 should score higher than position 3
    ndcg_first = ndcg_at_k([1, 2, 3], [1], 3)
    ndcg_last = ndcg_at_k([2, 3, 1], [1], 3)
    assert ndcg_first > ndcg_last
    assert ndcg_first == 1.0  # perfect ranking


def test_evaluate_users_aggregates_correctly():
    recs = {0: [1, 2, 3], 1: [4, 5, 6]}
    truth = {0: [1], 1: [9]}
    results = evaluate_users(recs, truth, k_values=[3])
    assert results["recall@3"] == 0.5
    assert results["hit_rate@3"] == 0.5
