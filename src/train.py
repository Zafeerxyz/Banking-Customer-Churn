from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering import create_features
from src.preprocessing import build_preprocessor


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # 2. Load prepared training data
    train_data = pd.read_csv("data/processed/train.csv")

    # 3. Separate features and target
    target = params["data"]["target"]

    X_train = train_data.drop(columns=[target])
    y_train = train_data[target]

    print("Training data shape:", X_train.shape)

    # 4. Build model pipeline
    model = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(create_features, validate=False),
            ),
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=params["model"]["n_estimators"],
                    learning_rate=params["model"]["learning_rate"],
                    max_depth=params["model"]["max_depth"],
                    random_state=params["model"]["random_state"],
                ),
            ),
        ]
    )

    # 5. Train model
    model.fit(X_train, y_train)

    print("Model training completed!")

    # 6. Save trained model
    model_path = Path(params["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    print(f"Model saved successfully at: {model_path}")


if __name__ == "__main__":
    main()
