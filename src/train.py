from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering import create_features
from src.preprocessing import build_preprocessor, clean_data


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # 2. Load dataset
    df = pd.read_csv(params["data"]["path"])

    # 3. Clean dataset
    df = clean_data(df)

    # 4. Remove leakage feature
    if "Complain" in df.columns:
        df = df.drop(columns=["Complain"])

    # 5. Separate features and target
    target = params["data"]["target"]

    X = df.drop(columns=[target])
    y = df[target]

    # 6. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # 7. Build model pipeline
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

    # 8. Train model
    model.fit(X_train, y_train)

    print("\nModel training completed!")

    # 9. Generate predictions
    y_probability = model.predict_proba(X_test)[:, 1]

    threshold = params["evaluation"]["threshold"]
    y_pred = (y_probability >= threshold).astype(int)

    # 10. Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\nModel Evaluation")
    print("----------------")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 11. Save trained model
    model_path = Path(params["artifacts"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    print(f"\nModel saved successfully at: {model_path}")

    # 12. Verify saved model
    loaded_model = joblib.load(model_path)

    sample_customer = X_test.iloc[[0]]

    prediction = loaded_model.predict(sample_customer)
    probability = loaded_model.predict_proba(sample_customer)[:, 1]

    print("\nSaved Model Verification")
    print("------------------------")
    print("Prediction:", prediction[0])
    print("Churn Probability:", probability[0])


if __name__ == "__main__":
    main()
