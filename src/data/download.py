"""
Downloads a category subset of the Amazon Reviews 2023 dataset (McAuley Lab, UCSD)
from HuggingFace and writes it to data/raw/ as parquet.

Why this dataset: each row has a user, an item (parent_asin), a rating/timestamp,
and item metadata includes both `categories` and `store` (brand-like field) —
exactly the node/edge types GraphRec-X's heterogeneous graph needs.

Usage:
    python -m src.data.download --category All_Beauty
    python -m src.data.download --category Electronics
"""
import argparse
import os

import pandas as pd
from datasets import load_dataset


def download_category(category: str, raw_dir: str) -> None:
    os.makedirs(raw_dir, exist_ok=True)

    print(f"[download] pulling reviews for category='{category}' ...")
    reviews = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw_review_{category}",
        trust_remote_code=True,
    )["full"]
    reviews_df = reviews.to_pandas()[
        ["user_id", "parent_asin", "rating", "timestamp", "verified_purchase"]
    ]
    reviews_path = os.path.join(raw_dir, f"reviews_{category}.parquet")
    reviews_df.to_parquet(reviews_path, index=False)
    print(f"[download] wrote {len(reviews_df):,} reviews -> {reviews_path}")

    print(f"[download] pulling item metadata for category='{category}' ...")
    meta = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        f"raw_meta_{category}",
        split="full",
        trust_remote_code=True,
    )
    meta_df = meta.to_pandas()[
        ["parent_asin", "main_category", "title", "average_rating", "categories", "store"]
    ]
    meta_path = os.path.join(raw_dir, f"meta_{category}.parquet")
    meta_df.to_parquet(meta_path, index=False)
    print(f"[download] wrote {len(meta_df):,} items -> {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="All_Beauty")
    parser.add_argument("--raw_dir", default="data/raw")
    args = parser.parse_args()

    download_category(args.category, args.raw_dir)
