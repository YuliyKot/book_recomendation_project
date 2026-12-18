from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from book_recommendation.data import FEATURE_COLUMNS


class BookRecommender:
    """Ranks candidate books by the model's estimated probability of a like."""

    def __init__(self, model: Pipeline) -> None:
        self._model = model

    def recommend(self, candidates: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        if top_n < 1:
            raise ValueError("top_n must be positive")
        missing = set(FEATURE_COLUMNS + ["book_id", "book_title"]).difference(
            candidates.columns
        )
        if missing:
            raise ValueError(f"Candidates are missing columns: {sorted(missing)}")
        if candidates.empty:
            return candidates.assign(like_probability=pd.Series(dtype=float))

        probabilities = self._model.predict_proba(candidates[FEATURE_COLUMNS])[:, 1]
        ranked = candidates[["book_id", "book_title"]].copy()
        ranked["like_probability"] = probabilities
        return ranked.sort_values(
            "like_probability", ascending=False
        ).head(top_n).reset_index(drop=True)
