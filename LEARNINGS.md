# MLOps Learning Log — Banking Customer Churn

# Day 1 — Project Setup and Problem Framing

## 1. Business Problem

Banks lose revenue and customer relationships when existing customers leave. The objective is to identify customers who are likely to churn so that the bank can take proactive retention measures.

## 2. Machine Learning Objective

Build a binary classification model to predict customer churn.

- Target column: `Exited`
- `0`: Customer stays
- `1`: Customer leaves

The model uses customer information and banking activity to predict the likelihood of churn.

## 3. Business Impact of Prediction Errors

- **False Negative:** A customer is predicted to stay but actually leaves. The bank misses a potential retention opportunity.
- **False Positive:** A customer is predicted to leave but actually stays. The bank may spend resources unnecessarily on retention.

## 4. Evaluation Metric

Primary metric: **F1-score**

F1-score balances precision and recall. It is useful because the dataset has an imbalanced target distribution, and accuracy alone does not adequately describe churn detection performance.

The business cost of false negatives and false positives will be examined further during model evaluation and threshold selection.

## 5. Baseline Model Results

Model: GradientBoostingClassifier

Classification threshold: 0.5

| Metric | Result |
|---|---:|
| Accuracy | 0.8685 |
| Precision | 0.7695 |
| Recall | 0.5074 |
| F1-score | 0.6115 |

### Confusion Matrix

```text
[[1530   62]
 [ 201  207]]
```

The model correctly identifies 207 churners but misses 201 actual churners.

This indicates that improving churn detection is an important future improvement area.

## 6. MLOps Concepts Practised

- Project structure and organization
- Configuration management using `params.yaml`
- Reproducible model training using a configuration file
- Dependency management using `requirements.txt`
- Code quality using Ruff
- Automated checks using pre-commit
- Git branches, commits and GitHub workflow

## 7. Key Learning

MLOps is not just about training a machine learning model. It involves organizing, reproducing, testing, tracking, deploying and maintaining the complete ML lifecycle.
