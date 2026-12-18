from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

from book_recommendation.config import ExperimentConfig
from book_recommendation.data import (
    FEATURE_COLUMNS,
    generate_dataset,
    split_dataset,
    validate_dataset,
)
from book_recommendation.metrics import get_metric_strategy
from book_recommendation.models import ModelFactory
from book_recommendation.recommender import BookRecommender


class ExperimentPipeline:
    """Facade: exposes one operation for the complete ML experiment."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config

    def run(self) -> dict:
        started = time.perf_counter()
        data = generate_dataset(
            n_samples=self.config.n_samples,
            random_state=self.config.random_state,
        )
        validate_dataset(data)

        x_train, x_test, y_train, y_test = split_dataset(
            data,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
        )

        model = ModelFactory.create(
            self.config.model_name, random_state=self.config.random_state
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        metric = get_metric_strategy(self.config.metric_name)
        metric_value = metric.calculate(y_test, predictions)
        report = classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )

        # Demonstration only: rank held-out candidate rows after evaluation.
        candidates = data.loc[x_test.index, ["book_id", "book_title"] + FEATURE_COLUMNS]
        recommendations = BookRecommender(model).recommend(candidates, top_n=5)

        duration = time.perf_counter() - started
        result = {
            "status": "success",
            "dataset": {
                "name": "synthetic_book_preferences",
                "n_samples": int(len(data)),
                "n_train": int(len(x_train)),
                "n_test": int(len(x_test)),
                "features": FEATURE_COLUMNS,
                "target": "liked",
            },
            "experiment": {
                "model": self.config.model_name,
                "metric": metric.name,
                "metric_value": round(metric_value, 4),
                "random_state": self.config.random_state,
                "test_size": self.config.test_size,
                "duration_seconds": round(duration, 4),
            },
            "classification_report": report,
            "top_recommendations": recommendations.to_dict(orient="records"),
        }
        self._save_result(result, self.config.output_path)
        return result

    @staticmethod
    def _save_result(result: dict, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
