from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ModelFactory:
    """Factory Method: centralizes creation of supported classification models."""

    @staticmethod
    def create(model_name: str, random_state: int = 42) -> Pipeline:
        if model_name == "logistic_regression":
            classifier = LogisticRegression(max_iter=1000, random_state=random_state)
        elif model_name == "random_forest":
            classifier = RandomForestClassifier(
                n_estimators=120,
                max_depth=8,
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            raise ValueError(
                f"Unknown model '{model_name}'. "
                "Choose 'logistic_regression' or 'random_forest'."
            )

        # The scaler is fitted only when the pipeline is fitted on X_train.
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )
