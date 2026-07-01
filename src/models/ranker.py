"""
Stage 3 model: a LightGBM ranker (LambdaMART-style, via lightgbm's `lambdarank`
objective) that takes the ~100 survivors of Stage 2 and produces the final top-10
order. GBDTs are used here on purpose — at this candidate-set scale, tabular
features beat deep nets on speed and interpretability, which is exactly why real
ranking systems still lean on them at this stage of the funnel.
"""
import os
from typing import List

import lightgbm as lgb
import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "gnn_score",
    "two_tower_score",
    "item_popularity",
    "item_avg_rating",
    "days_since_last_user_interaction",
    "user_total_interactions",
]


def build_features(
    candidates: pd.DataFrame,
    gnn_scores: dict,
    two_tower_scores: dict,
    item_popularity: pd.Series,
    item_avg_rating: pd.Series,
    user_recency: pd.Series,
    user_total_interactions: pd.Series,
) -> pd.DataFrame:
    """
    `candidates` must have columns [user_idx, item_idx, label] where label is 1
    for the held-out positive and 0 for sampled negatives, grouped by user_idx
    (LightGBM's lambdarank objective needs grouped, not shuffled, rows).
    """
    df = candidates.copy()
    df["gnn_score"] = df.apply(lambda r: gnn_scores.get((r.user_idx, r.item_idx), 0.0), axis=1)
    df["two_tower_score"] = df.apply(lambda r: two_tower_scores.get((r.user_idx, r.item_idx), 0.0), axis=1)
    df["item_popularity"] = df["item_idx"].map(item_popularity).fillna(0)
    df["item_avg_rating"] = df["item_idx"].map(item_avg_rating).fillna(0)
    df["days_since_last_user_interaction"] = df["user_idx"].map(user_recency).fillna(9999)
    df["user_total_interactions"] = df["user_idx"].map(user_total_interactions).fillna(0)
    return df


class LightGBMRanker:
    def __init__(self, num_leaves: int = 63, learning_rate: float = 0.05,
                 n_estimators: int = 300, early_stopping_rounds: int = 20):
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            n_estimators=n_estimators,
        )
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame,
             feature_columns: List[str] = FEATURE_COLUMNS):
        train_df = train_df.sort_values("user_idx")
        val_df = val_df.sort_values("user_idx")

        train_group = train_df.groupby("user_idx").size().to_numpy()
        val_group = val_df.groupby("user_idx").size().to_numpy()

        self.model.fit(
            train_df[feature_columns], train_df["label"],
            group=train_group,
            eval_set=[(val_df[feature_columns], val_df["label"])],
            eval_group=[val_group],
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
        )

    def predict(self, df: pd.DataFrame, feature_columns: List[str] = FEATURE_COLUMNS) -> np.ndarray:
        return self.model.predict(df[feature_columns])

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.booster_.save_model(path)

    def load(self, path: str):
        self.model = lgb.Booster(model_file=path)
        return self

    def feature_importance(self, feature_columns: List[str] = FEATURE_COLUMNS) -> pd.Series:
        booster = self.model.booster_ if hasattr(self.model, "booster_") else self.model
        return pd.Series(booster.feature_importance(), index=feature_columns).sort_values(ascending=False)
