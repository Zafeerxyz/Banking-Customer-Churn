import json
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

COMPARISON_PATH = ROOT_DIR / "reports" / "model_comparison.json"
PARAMS_PATH = ROOT_DIR / "params.yaml"
DECISION_PATH = ROOT_DIR / "reports" / "promotion_decision.json"

MODEL_NAME = "Banking-Customer-Churn"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()


# --------------------------------------------------
# Load configuration and reports
# --------------------------------------------------


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_params():
    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# --------------------------------------------------
# Promotion checks
# --------------------------------------------------


def evaluate_promotion(comparison, promotion_config):

    champion = comparison["models"]["v1_baseline"]["validation"]
    challenger = comparison["models"]["v2_optuna"]["validation"]

    champion_metrics = champion["best_threshold_result"]
    challenger_metrics = challenger["best_threshold_result"]

    champion_f1 = champion_metrics["f1_score"]
    challenger_f1 = challenger_metrics["f1_score"]

    champion_recall = champion_metrics["recall"]
    challenger_recall = challenger_metrics["recall"]

    champion_cost = champion_metrics["total_cost"]
    challenger_cost = challenger_metrics["total_cost"]

    f1_improvement = (
        (challenger_f1 - champion_f1) / champion_f1 if champion_f1 > 0 else 0
    )

    checks = {
        "f1_improvement": {
            "passed": (f1_improvement >= promotion_config["min_f1_improvement"]),
            "actual": f1_improvement,
            "required": promotion_config["min_f1_improvement"],
        },
        "minimum_recall": {
            "passed": (challenger_recall >= promotion_config["min_recall"]),
            "actual": challenger_recall,
            "required": promotion_config["min_recall"],
        },
        "business_cost": {
            "passed": (
                challenger_cost
                <= champion_cost + promotion_config["max_business_cost_increase"]
            ),
            "actual": challenger_cost,
            "champion_cost": champion_cost,
            "maximum_allowed": (
                champion_cost + promotion_config["max_business_cost_increase"]
            ),
        },
    }

    # Check recall for meaningful segments only.
    segment_results = []

    for segment_type in ["geography_segments", "age_segments"]:
        for segment in challenger[segment_type]:
            if (
                segment["customers"] < promotion_config["min_segment_customers"]
                or segment["actual_churners"] == 0
            ):
                continue

            passed = segment["recall"] >= promotion_config["min_segment_recall"]

            segment_results.append(
                {
                    "segment_type": segment_type,
                    "segment": segment["segment"],
                    "recall": segment["recall"],
                    "required_recall": (promotion_config["min_segment_recall"]),
                    "passed": passed,
                }
            )

    checks["segment_recall"] = {
        "passed": all(item["passed"] for item in segment_results),
        "details": segment_results,
    }

    approved = all(check["passed"] for check in checks.values())

    return {
        "approved": approved,
        "checks": checks,
        "metrics": {
            "champion_f1": champion_f1,
            "challenger_f1": challenger_f1,
            "f1_improvement": f1_improvement,
            "champion_recall": champion_recall,
            "challenger_recall": challenger_recall,
            "champion_validation_cost": champion_cost,
            "challenger_validation_cost": challenger_cost,
        },
    }


# --------------------------------------------------
# Promote challenger if all checks pass
# --------------------------------------------------


def promote_model(decision):

    if not decision["approved"]:
        print("\nPromotion rejected.")
        print("Current champion will remain unchanged.")
        return

    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")

    challenger = client.get_model_version_by_alias(MODEL_NAME, "challenger")

    old_champion_version = champion.version
    new_champion_version = challenger.version

    # Move aliases.
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        new_champion_version,
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        "challenger",
        old_champion_version,
    )

    # Update descriptive tags.
    client.set_model_version_tag(
        MODEL_NAME,
        old_champion_version,
        "role",
        "previous_champion",
    )

    client.set_model_version_tag(
        MODEL_NAME,
        new_champion_version,
        "role",
        "champion",
    )

    print("\nModel promotion successful.")
    print(f"Previous champion: V{old_champion_version}")
    print(f"New champion: V{new_champion_version}")


# --------------------------------------------------
# Main
# --------------------------------------------------


def main():

    comparison = load_json(COMPARISON_PATH)
    params = load_params()

    promotion_config = params["promotion"]

    decision = evaluate_promotion(
        comparison,
        promotion_config,
    )

    decision["model_name"] = MODEL_NAME
    decision["promotion_policy"] = promotion_config

    DECISION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(DECISION_PATH, "w", encoding="utf-8") as file:
        json.dump(decision, file, indent=4)

    print("\n========== PROMOTION DECISION ==========")

    for name, result in decision["checks"].items():
        print(f"{name}: {'PASS' if result['passed'] else 'FAIL'}")

    print(
        "\nFinal decision:",
        "APPROVED" if decision["approved"] else "REJECTED",
    )

    promote_model(decision)


if __name__ == "__main__":
    main()
