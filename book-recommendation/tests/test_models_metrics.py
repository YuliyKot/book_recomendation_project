import pytest

from book_recommendation.metrics import get_metric_strategy
from book_recommendation.models import ModelFactory


def test_factory_creates_supported_model():
    model = ModelFactory.create("logistic_regression", random_state=3)
    assert "classifier" in model.named_steps
    assert "scaler" in model.named_steps


def test_factory_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        ModelFactory.create("not-a-model")


def test_metric_strategy_calculates_f1():
    metric = get_metric_strategy("f1")
    assert metric.calculate([0, 1, 1], [0, 1, 0]) == pytest.approx(2 / 3)


def test_metric_strategy_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unknown metric"):
        get_metric_strategy("roc_auc")
