from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "genre_match",
    "author_affinity",
    "popularity",
    "length_match",
    "recency_score",
]
TARGET_COLUMN = "liked"
METADATA_COLUMNS = ["user_id", "book_id", "book_title"]


def generate_dataset(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic user-book interaction dataset."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")

    rng = np.random.default_rng(random_state)
    genre_match = rng.uniform(0, 1, n_samples)
    author_affinity = rng.uniform(0, 1, n_samples)
    popularity = rng.uniform(0, 1, n_samples)
    length_match = rng.uniform(0, 1, n_samples)
    recency_score = rng.uniform(0, 1, n_samples)

    # A synthetic preference signal with noise; this is not real user behavior.
    score = (
        1.8 * genre_match
        + 1.2 * author_affinity
        + 0.35 * popularity
        + 0.9 * length_match
        + 0.25 * recency_score
        - 1.75
        + rng.normal(0, 0.65, n_samples)
    )
    liked = (score > 0).astype(int)

    return pd.DataFrame(
        {
            "user_id": rng.integers(1, 101, n_samples),
            "book_id": rng.integers(1, 501, n_samples),
            "book_title": [f"Book {i:04d}" for i in range(n_samples)],
            "genre_match": genre_match,
            "author_affinity": author_affinity,
            "popularity": popularity,
            "length_match": length_match,
            "recency_score": recency_score,
            "liked": liked,
        }
    )


def validate_dataset(data: pd.DataFrame) -> None:
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN] + METADATA_COLUMNS)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Dataset must not be empty")
    if data[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Feature columns must not contain missing values")
    if not np.isfinite(data[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Feature columns must contain only finite numbers")
    if not set(data[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target column 'liked' must contain only 0 and 1")
    if data[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Target column must contain both classes 0 and 1")


def split_dataset(
    data: pd.DataFrame, test_size: float, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    validate_dataset(data)
    x = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
