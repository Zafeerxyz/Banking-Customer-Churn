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



# Day 2 — Data and Model Versioning with DVC

## 1. Why DVC?

Git is designed to version source code and small text files. Machine learning projects also contain large datasets and model artifacts.

DVC (Data Version Control) helps us:
- Track large datasets and model files.
- Version data alongside Git commits.
- Store data in a remote storage location.
- Reproduce ML pipelines.
- Compare experiments and metrics.

**Git tracks the metadata; DVC tracks and manages the actual data and artifacts.**

## 2. Dataset Versioning

Tracked the raw dataset:

```bash
dvc add data/raw/Customer_Churn.csv
```

This generated:
- `Customer_Churn.csv.dvc` — dataset tracking metadata.
- `.gitignore` — prevents the raw dataset from being committed directly to Git.

Dataset versions created:

| Version | Rows |
|---|---:|
| V1 | 10,000 |
| V2 | 9,900 |

Used Git commits and `dvc checkout` to switch between dataset versions.

## 3. DVC Remote Storage

Configured a local remote:

```bash
dvc remote add --local -d localstorage "C:/Users/Zafeer/dvc-storage/banking-churn"
```

Important commands:

```bash
dvc push
dvc pull
dvc remote list
```

- `dvc push`: uploads tracked data and artifacts to remote storage.
- `dvc pull`: downloads tracked data and artifacts.
- `dvc remote list`: displays configured remotes.

Note: The current remote is local storage, not cloud storage.

## 4. DVC Pipeline

Created a three-stage pipeline in `dvc.yaml`.

| Stage | Script | Responsibility |
|---|---|---|
| Prepare | `src/prepare.py` | Clean data and create train/test datasets |
| Train | `src/train.py` | Train the Gradient Boosting model |
| Evaluate | `src/evaluate.py` | Calculate and save evaluation metrics |

Executed the pipeline:

```bash
dvc repro
```

DVC uses dependencies, parameters, and output hashes to determine which stages need to run.

The `dvc.lock` file records the pipeline state and dependency/output information.

## 5. Parameters and Experiments

Changed the model parameter:

```yaml
n_estimators: 100
```

to:

```yaml
n_estimators: 150
```

Ran:

```bash
dvc exp run
dvc params diff
dvc metrics diff
dvc exp show
```

### Experiment results

| Metric | Baseline (100) | Experiment (150) |
|---|---:|---:|
| Accuracy | 0.8685 | 0.8665 |
| Precision | 0.7695 | 0.7527 |
| Recall | 0.5074 | 0.5147 |
| F1-score | 0.6115 | 0.6114 |

**Observation:** Increasing estimators from 100 to 150 slightly increased recall, but reduced precision and accuracy. F1-score remained almost unchanged.

More estimators do not automatically mean a better model.

## 6. Fresh Clone Validation

Cloned the repository and switched to the MLOps feature branch.

Restored DVC files and checked the pipeline:

```bash
dvc pull
dvc repro
dvc metrics show
dvc status
```

Validation results:

- Raw dataset restored: 9,900 rows.
- DVC status: Data and pipelines are up to date.
- Metrics successfully displayed.

Fresh-clone metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.86566 |
| Precision | 0.78049 |
| Recall | 0.47525 |
| F1-score | 0.59077 |

This validates that the tracked dataset and pipeline outputs can be restored in a fresh clone using the configured DVC remote.

## 7. Key Learnings

1. Git and DVC solve different version-control problems.
2. Dataset changes can be tracked through `.dvc` metadata.
3. `dvc.yaml` defines pipeline stages.
4. `dvc.lock` records the pipeline's resolved state.
5. `dvc repro` executes only stages that need updating.
6. `params.yaml` makes experiments configurable.
7. DVC experiments help compare parameter changes.
8. Reproducibility requires versioning both code and data.

## 8. Important Commands — Quick Revision

```bash
dvc init
dvc add <file>
dvc push
dvc pull
dvc checkout
dvc repro
dvc status
dvc metrics show
dvc metrics diff
dvc params diff
dvc exp run
dvc exp show
```

**Day 2 outcome:** Implemented dataset versioning, configured DVC storage, built a three-stage ML pipeline, compared experiments, and validated restoration in a fresh clone.



## Day 6 — Docker Compose Multi-Container Setup

### Architecture

Created a multi-container setup using Docker Compose.

Services:
- FastAPI: Port 8083
- MLflow: Port 5000

### MLflow Configuration
- Used existing SQLite tracking database.
- Mounted existing MLflow artifacts directory.
- Enabled MLflow artifact serving.
- Configured allowed hosts for internal Docker communication.
- Added MLflow health check.

### FastAPI Configuration
- Connected to MLflow using http://mlflow:5000.
- Loaded registered model Banking-Customer-Churn.
- Loaded champion alias, version 1.
- Persisted prediction logs using a bind-mounted SQLite database.

### Validation Results

| Test | Result |
|---|---|
| MLflow container health | Passed |
| FastAPI container health | Passed |
| API readiness | Passed |
| Champion model loading | Passed |
| Prediction endpoint | Passed |
| Prediction logging | Passed |

### Sample Prediction

- Prediction: 0 (No Churn)
- Churn probability: 0.0485
- Decision threshold: 0.10
- Model version: 1
- Prediction latency: 85.57 ms
- Prediction record ID: 23

### Key Learnings

- Docker Compose manages multiple related containers.
- Containers communicate through service names.
- Bind mounts preserve application data outside containers.
- Health checks help control service startup dependencies.
- MLflow can serve registered models to containerized APIs.