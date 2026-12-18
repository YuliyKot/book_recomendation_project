import pandas as pd
import pytest

from book_recommendation.data import FEATURE_COLUMNS, generate_dataset
from book_recommendation.models import ModelFactory
from book_recommendation.recommender import BookRecommender


def test_recommender_returns_descending_probabilities():
    data = generate_dataset(n_samples=300, random_state=8)
    model = ModelFactory.create("logistic_regression")
    model.fit(data[FEATURE_COLUMNS], data["liked"])

    candidates = data[["book_id", "book_title"] + FEATURE_COLUMNS].head(20)
    ranked = BookRecommender(model).recommend(candidates, top_n=7)

    assert len(ranked) == 7
    assert ranked["like_probability"].is_monotonic_decreasing
    assert ranked["like_probability"].between(0, 1).all()


def test_recommender_rejects_zero_top_n():
    data = generate_dataset(n_samples=300)
    model = ModelFactory.create("logistic_regression")
    model.fit(data[FEATURE_COLUMNS], data["liked"])
    candidates = data[["book_id", "book_title"] + FEATURE_COLUMNS].head(5)

    with pytest.raises(ValueError, match="top_n"):
        BookRecommender(model).recommend(candidates, top_n=0)
