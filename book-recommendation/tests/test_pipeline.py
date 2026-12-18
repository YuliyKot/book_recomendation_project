import json

from book_recommendation.config import ExperimentConfig
from book_recommendation.pipeline import ExperimentPipeline


def test_complete_pipeline_saves_valid_result(tmp_path):
    output = tmp_path / "nested" / "result.json"
    config = ExperimentConfig(
        n_samples=300,
        random_state=5,
        output_path=output,
    )
    result = ExperimentPipeline(config).run()

    assert result["status"] == "success"
    assert result["dataset"]["n_samples"] == 300
    assert result["experiment"]["metric"] == "f1"
    assert 0.0 <= result["experiment"]["metric_value"] <= 1.0
    assert len(result["top_recommendations"]) == 5
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["status"] == "success"
