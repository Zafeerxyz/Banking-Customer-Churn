from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import yaml
from scipy import sparse


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    target = params["data"]["target"]

    # 2. Load training data
    train_data = pd.read_csv("data/processed/train.csv")

    X_train = train_data.drop(columns=[target])

    # 3. Load the existing champion model
    model_path = params["artifacts"]["model_path"]
    pipeline = joblib.load(model_path)

    print("Champion model loaded.")

    # 4. Select a sample for SHAP analysis
    X_sample = X_train.sample(
        n=min(500, len(X_train)),
        random_state=42,
    )

    # 5. Apply the pipeline's feature engineering
    engineered_data = pipeline.named_steps["feature_engineering"].transform(X_sample)

    # 6. Apply preprocessing
    preprocessor = pipeline.named_steps["preprocessor"]

    transformed_data = preprocessor.transform(engineered_data)

    # Convert sparse matrix to dense if necessary
    if sparse.issparse(transformed_data):
        transformed_data = transformed_data.toarray()

    # 7. Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    transformed_data = pd.DataFrame(
        transformed_data,
        columns=feature_names,
        index=X_sample.index,
    )

    # 8. Extract Gradient Boosting estimator
    estimator = pipeline.named_steps["model"]

    # 9. Calculate SHAP values
    explainer = shap.TreeExplainer(estimator)

    shap_values = explainer.shp_values(transformed_data)

    # Handle SHAP versions that return separate class values
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    print("SHAP values calculated successfully.")

    # 10. Create output directory
    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 11. Global SHAP summary plot
    plt.figure(figsize=(10, 8))

    shap.summary_plot(
        shap_values,
        transformed_data,
        feature_names=feature_names,
        show=False,
    )

    plt.title("SHAP Summary - Customer Churn")
    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_summary.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # 12. Global feature importance plot
    plt.figure(figsize=(10, 8))

    shap.summary_plot(
        shap_values,
        transformed_data,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )

    plt.title("SHAP Feature Importance - Customer Churn")
    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # 13. Print top 10 features by mean absolute SHAP value
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_absolute_shap": abs(shap_values).mean(axis=0),
        }
    )

    importance = importance.sort_values(
        by="mean_absolute_shap",
        ascending=False,
    )

    print("\nTop 10 Important Features")
    print("-------------------------")
    print(importance.head(10).to_string(index=False))

    importance.to_csv(
        output_dir / "shap_feature_importance.csv",
        index=False,
    )

    print("\nSHAP reports saved successfully.")


if __name__ == "__main__":
    main()
