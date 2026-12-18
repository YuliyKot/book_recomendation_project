import pandas as pd
import pytest

from book_recommendation.data import (
    generate_dataset,
    split_dataset,
    validate_dataset,
)


def test_generated_dataset_passes_validation():
    data = generate_dataset(n_samples=300, random_state=7)
    validate_dataset(data)
    assert len(data) == 300
    assert set(data["liked"].unique()) == {0, 1}


def test_validation_rejects_missing_feature():
    data = generate_dataset(n_samples=300)
    data = data.drop(columns=["genre_match"])
    with pytest.raises(ValueError, match="missing columns"):
        validate_dataset(data)


def test_split_is_reproducible():
    data = generate_dataset(n_samples=300, random_state=11)
    first = split_dataset(data, test_size=0.25, random_state=19)
    second = split_dataset(data, test_size=0.25, random_state=19)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
