from typing import Protocol

from sklearn.metrics import accuracy_score, f1_score


class MetricStrategy(Protocol):
    """Strategy interface for interchangeable classification metrics."""

    name: str

    def calculate(self, y_true, y_pred) -> float:
        ...


class F1Strategy:
    name = "f1"

    def calculate(self, y_true, y_pred) -> float:
        return float(f1_score(y_true, y_pred, zero_division=0))


class AccuracyStrategy:
    name = "accuracy"

    def calculate(self, y_true, y_pred) -> float:
        return float(accuracy_score(y_true, y_pred))


def get_metric_strategy(metric_name: str) -> MetricStrategy:
    strategies: dict[str, MetricStrategy] = {
        "f1": F1Strategy(),
        "accuracy": AccuracyStrategy(),
    }
    try:
        return strategies[metric_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown metric '{metric_name}'. Choose 'f1' or 'accuracy'."
        ) from exc
