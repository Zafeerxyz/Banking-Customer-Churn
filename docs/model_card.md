# Model Card — Banking Customer Churn Prediction

## 1. Model Overview

| Field | Description |
|---|---|
| Project | Banking Customer Churn Prediction |
| Task | Binary classification |
| Objective | Predict whether a bank customer is likely to leave |
| Target variable | `Exited` |
| Experiment tracking | MLflow |
| Model registry | `Banking-Customer-Churn` |
| Current champion | Version 1 — Baseline |
| Challenger | Version 2 — Optuna-tuned |

## 2. Intended Use

This model is intended to help banking teams identify customers who may be at risk of leaving.

Predictions can support customer-retention analysis and help prioritize customers for further review.

The model should support human decision-making, not automatically determine customer treatment.

## 3. Training Data

- Dataset: `Customer_Churn.csv`
- Original dataset size: 10,000 rows.
- Target: `Exited`
- Train/test split: 80/20.
- Random state: 42.
- Preprocessing removes identifier columns such as `RowNumber`, `CustomerId`, and `Surname`.
- The feature `Complain` is excluded because it was identified as a potential target-leakage feature.

## 4. Model Details

### Version 1 — Baseline Champion

Algorithm: `GradientBoostingClassifier`

Baseline configuration:

- `n_estimators`: 100
- `learning_rate`: 0.1
- `max_depth`: 3
- `random_state`: 42

### Version 2 — Optuna Challenger

Version 2 was trained using hyperparameter optimization with Optuna.

Best parameters:

- `n_estimators`: 213
- `learning_rate`: 0.0770
- `max_depth`: 5
- `min_samples_split`: 17
- `min_samples_leaf`: 9
- `subsample`: 0.8076

Best cross-validation F1 score: 0.58816.

## 5. Evaluation

### Initial model-family comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.869 | 0.770 | 0.507 | 0.612 | 0.876 |
| Random Forest | 0.868 | 0.788 | 0.483 | 0.599 | 0.864 |
| Logistic Regression | 0.858 | 0.729 | 0.480 | 0.579 | 0.852 |

### Cost-based threshold evaluation

| Metric | V1 | V2 |
|---|---:|---:|
| Selected validation threshold | 0.04 | 0.06 |
| Validation F1 | 0.4053 | 0.4782 |
| Validation recall | 0.9816 | 0.9233 |
| Validation precision | 0.2554 | 0.3226 |
| Validation business cost | ₹526,500 | ₹566,000 |
| Validation Brier score | 0.1032 | 0.1049 |

Test-set results:

| Metric | V1 | V2 |
|---|---:|---:|
| Test F1 | 0.3966 | 0.4725 |
| Test recall | 0.9828 | 0.9461 |
| Test business cost | ₹676,500 | ₹640,000 |

**Evaluation note:** Validation results are used for model selection and promotion decisions. Test results are retained for independent final evaluation.

## 6. Business Cost Configuration

The evaluation uses the following business-cost assumptions:

- False negative cost: ₹10,000.
- False positive cost: ₹500.

A false negative represents a customer who actually churns but is predicted as not churning.

A false positive represents a customer predicted to churn who actually does not churn.

The classification threshold is selected using business cost and evaluation metrics rather than automatically relying on 0.5.

## 7. Segment Evaluation

Model performance was evaluated across customer age groups and geographical segments.

Version 2 showed weak recall in some age segments:

- Age 25–34: recall approximately 0.7568.
- Under 25: recall approximately 0.6364.

These results indicate that overall model performance does not guarantee consistent performance across every customer segment.

The promotion policy excludes groups below the configured minimum customer count from segment guardrail checks.

## 8. Explainability

SHAP was used to inspect feature contributions and understand the champion model's predictions.

The SHAP summary analysis provides a global view of feature importance and contribution patterns.

SHAP explanations describe model behavior; they do not establish causal relationships.

## 9. Promotion Decision

The MLflow model registry contains:

| Version | Role |
|---|---|
| Version 1 | Champion |
| Version 2 | Challenger |

The promotion script evaluates:

- Minimum F1 improvement.
- Minimum overall recall.
- Business-cost comparison.
- Minimum segment recall.

### Version 2 promotion result

| Check | Result |
|---|---|
| F1 improvement | PASS |
| Minimum recall | PASS |
| Business cost | FAIL |
| Segment recall | FAIL |

**Final decision: REJECTED**

Version 2 improved validation F1, but it failed the business-cost and segment-recall guardrails.

Therefore, Version 1 remains the champion and Version 2 remains the challenger.

## 10. Limitations and Risks

- Model predictions are probabilistic and are not guarantees of customer churn.
- Threshold selection affects false positives and false negatives.
- Some customer segments have lower recall.
- The dataset may not represent future customer behavior perfectly.
- Feature relationships may change over time.
- SHAP explanations should not be interpreted as causal explanations.
- Business-cost assumptions should be reviewed with relevant stakeholders.

## 11. Responsible Use

- Use predictions as decision-support information.
- Do not use predictions as the sole basis for consequential customer decisions.
- Monitor performance across customer segments.
- Re-evaluate the model when new data becomes available.
- Review business-cost assumptions and promotion criteria periodically.

## 12. Model Governance

- Experiment tracking: MLflow.
- Model registry: `Banking-Customer-Churn`.
- Champion alias: Version 1.
- Challenger alias: Version 2.
- Promotion logic: `src/promote.py`.
- Evaluation reports: `reports/`.

---

**Document status:** Day 4 model card  
**Current production candidate:** Version 1 (Champion)  
**Last promotion decision:** Version 2 rejected
