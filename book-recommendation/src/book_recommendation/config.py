from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str = "logistic_regression"
    metric_name: str = "f1"
    random_state: int = 42
    test_size: float = 0.25
    n_samples: int = 1200
    output_path: Path = Path("reports/result.json")

    def __post_init__(self) -> None:
        if not 0.1 <= self.test_size <= 0.5:
            raise ValueError("test_size must be between 0.1 and 0.5")
        if self.n_samples < 100:
            raise ValueError("n_samples must be at least 100")
