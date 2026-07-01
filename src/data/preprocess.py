"""
Cleans raw reviews + metadata, applies k-core filtering (drop sparse users/items —
standard recsys practice so the graph isn't dominated by one-interaction nodes),
builds contiguous integer ID mappings, and produces a temporal leave-one-out split:
each user's last interaction -> test, second-to-last -> validation, rest -> train.
This mirrors how production recsys eval works (predict the future, not a random hole).

Usage:
    python -m src.data.preprocess --category All_Beauty
"""
import argparse
import os

import pandas as pd
import yaml


def k_core_filter(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Iteratively drop users/items with fewer than k interactions until stable."""
    while True:
        user_counts = df["user_id"].value_counts()
        item_counts = df["parent_asin"].value_counts()
        keep_users = user_counts[user_counts >= k].index
        keep_items = item_counts[item_counts >= k].index
        new_df = df[df["user_id"].isin(keep_users) & df["parent_asin"].isin(keep_items)]
        if len(new_df) == len(df):
            return new_df
        df = new_df


def temporal_split(df: pd.DataFrame):
    df = df.sort_values(["user_id", "timestamp"])
    df["rank_desc"] = df.groupby("user_id")["timestamp"].rank(method="first", ascending=False)
    test = df[df["rank_desc"] == 1]
    val = df[df["rank_desc"] == 2]
    train = df[df["rank_desc"] > 2]
    return train.drop(columns="rank_desc"), val.drop(columns="rank_desc"), test.drop(columns="rank_desc")


def build_item_metadata(meta_df: pd.DataFrame) -> pd.DataFrame:
    meta_df = meta_df.copy()
    # `categories` arrives as a list per item; take the most specific (last) entry.
    meta_df["category"] = meta_df["categories"].apply(
        lambda c: c[-1] if isinstance(c, (list, tuple)) and len(c) > 0 else "unknown"
    )
    meta_df["brand"] = meta_df["store"].fillna("unknown_brand")
    return meta_df[["parent_asin", "category", "brand", "title", "average_rating"]]


def main(category: str, raw_dir: str, processed_dir: str, k_core: int, max_interactions: int):
    os.makedirs(processed_dir, exist_ok=True)

    reviews = pd.read_parquet(os.path.join(raw_dir, f"reviews_{category}.parquet"))
    meta = pd.read_parquet(os.path.join(raw_dir, f"meta_{category}.parquet"))

    if len(reviews) > max_interactions:
        reviews = reviews.sample(n=max_interactions, random_state=42)

    reviews = k_core_filter(reviews, k_core)
    print(f"[preprocess] after {k_core}-core filtering: {len(reviews):,} interactions, "
          f"{reviews['user_id'].nunique():,} users, {reviews['parent_asin'].nunique():,} items")

    item_meta = build_item_metadata(meta)
    item_meta = item_meta[item_meta["parent_asin"].isin(reviews["parent_asin"].unique())]

    # Contiguous integer ID maps — required by both PyG and the embedding tables.
    user_ids = sorted(reviews["user_id"].unique())
    item_ids = sorted(reviews["parent_asin"].unique())
    user2idx = {u: i for i, u in enumerate(user_ids)}
    item2idx = {a: i for i, a in enumerate(item_ids)}

    reviews["user_idx"] = reviews["user_id"].map(user2idx)
    reviews["item_idx"] = reviews["parent_asin"].map(item2idx)
    item_meta["item_idx"] = item_meta["parent_asin"].map(item2idx)

    categories = sorted(item_meta["category"].unique())
    brands = sorted(item_meta["brand"].unique())
    cat2idx = {c: i for i, c in enumerate(categories)}
    brand2idx = {b: i for i, b in enumerate(brands)}
    item_meta["category_idx"] = item_meta["category"].map(cat2idx)
    item_meta["brand_idx"] = item_meta["brand"].map(brand2idx)

    train, val, test = temporal_split(reviews)

    train.to_parquet(os.path.join(processed_dir, "train.parquet"), index=False)
    val.to_parquet(os.path.join(processed_dir, "val.parquet"), index=False)
    test.to_parquet(os.path.join(processed_dir, "test.parquet"), index=False)
    item_meta.to_parquet(os.path.join(processed_dir, "item_metadata.parquet"), index=False)

    pd.Series(user2idx).to_json(os.path.join(processed_dir, "user2idx.json"))
    pd.Series(item2idx).to_json(os.path.join(processed_dir, "item2idx.json"))
    pd.Series(cat2idx).to_json(os.path.join(processed_dir, "cat2idx.json"))
    pd.Series(brand2idx).to_json(os.path.join(processed_dir, "brand2idx.json"))

    print(f"[preprocess] train={len(train):,} val={len(val):,} test={len(test):,}")
    print(f"[preprocess] {len(categories):,} categories, {len(brands):,} brands")
    print(f"[preprocess] wrote outputs to {processed_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="All_Beauty")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    main(
        category=args.category,
        raw_dir=cfg["paths"]["raw_dir"],
        processed_dir=cfg["paths"]["processed_dir"],
        k_core=cfg["dataset"]["k_core"],
        max_interactions=cfg["dataset"]["max_interactions"],
    )
