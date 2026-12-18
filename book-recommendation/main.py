from __future__ import annotations

import argparse
import json

from book_recommendation.config import ExperimentConfig
from book_recommendation.pipeline import ExperimentPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the book-preference classification and recommendation demo."
    )
    parser.add_argument(
        "--model",
        choices=["logistic_regression", "random_forest"],
        default="logistic_regression",
    )
    parser.add_argument("--metric", choices=["f1", "accuracy"], default="f1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/result.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        model_name=args.model,
        metric_name=args.metric,
        random_state=args.seed,
        output_path=__import__("pathlib").Path(args.output),
    )
    result = ExperimentPipeline(config).run()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
