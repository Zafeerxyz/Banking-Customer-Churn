# Banking Customer Churn Prediction | End-to-End ML & MLOps

An end-to-end machine learning and MLOps project that predicts customer churn in the banking industry. This project covers the complete machine learning lifecycle, from data preprocessing and model development to model serving, experiment tracking, containerization, CI/CD, and monitoring.

The goal is to demonstrate how a machine learning model can be developed and integrated into a reproducible, deployable, and monitorable application.

---

## Project Overview

Customer churn occurs when customers stop using a bank's products or services. Identifying customers who are likely to leave helps financial institutions take proactive retention measures.

This project uses supervised machine learning classification models to predict whether a banking customer is likely to churn.

Beyond model development, the project implements MLOps practices to support model management, API deployment, experiment tracking, and application monitoring.

### Key Features

- Exploratory Data Analysis and data preprocessing.
- Feature engineering and classification model development.
- Model comparison and hyperparameter optimization.
- Class imbalance analysis and handling.
- Flask-based web application.
- FastAPI-based REST API for model serving.
- MLflow experiment tracking and model registry.
- DVC for data and pipeline versioning.
- Docker and Docker Compose deployment.
- GitHub Actions CI/CD workflows.
- Prometheus and Grafana monitoring.
- Evidently AI for data-drift analysis.
- Prediction logging and request tracking.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Hyperparameter Optimization | Optuna |
| Web Application | Flask |
| API Development | FastAPI |
| Data Validation | Pydantic |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Monitoring | Prometheus, Grafana |
| Data Drift | Evidently AI |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## Machine Learning Workflow

The project follows a structured machine learning workflow.

### 1. Data Understanding and EDA

- Explore customer demographics and banking information.
- Analyze numerical and categorical features.
- Identify missing values and invalid records.
- Examine the target variable distribution.
- Investigate relationships between customer attributes and churn.

### 2. Data Preprocessing

- Handle missing values.
- Identify and handle invalid data.
- Process numerical and categorical features.
- Prepare training, validation, and testing datasets.
- Address class imbalance within the training workflow.

### 3. Feature Engineering

Create additional features to improve the representation of customer behavior.

Examples include:
- Balance-to-salary ratio.
- Age groups.
- Zero-balance indicators.
- Product-risk indicators.

### 4. Model Development

Explore and compare classification algorithms, including:

- Gradient Boosting Classifier.
- XGBoost Classifier.

### 5. Model Evaluation

Evaluate models using classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Model evaluation considers the impact of false positives and false negatives rather than relying only on accuracy.

### 6. Hyperparameter Optimization

Experiment with hyperparameter configurations to improve model performance and identify suitable model settings.

### 7. Model Selection

Select the model based on evaluation results and manage the selected model through MLflow Model Registry.

---

## Application Architecture

The project separates the web interface, prediction API, model management, and monitoring components.

### Flask Web Application

Flask provides a web-based interface for customer churn predictions.

Features:
- Customer information input.
- Model-based churn prediction.
- Churn probability display.
- Decision-threshold-based classification.
- Prediction result presentation.

### FastAPI Model Serving

FastAPI provides a dedicated REST API for serving the registered machine learning model.

The API loads the Champion model from MLflow Model Registry during application startup.

**API capabilities:**
- Single-customer predictions.
- Batch predictions.
- Pydantic request validation.
- Model readiness checks.
- Model version information.
- Configurable decision threshold.
- Unique request ID generation.
- Structured request and latency logging.
- Prediction logging.
- Prometheus metrics instrumentation.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| GET | `/ready` | Model readiness check |
| GET | `/version` | Model version information |
| POST | `/api/v1/predict` | Single-customer prediction |
| POST | `/api/v1/predict/batch` | Batch customer predictions |
| GET | `/metrics` | Prometheus metrics |

Interactive API documentation is available through Swagger UI.

---

## MLOps Implementation

### MLflow — Experiment Tracking and Model Registry

MLflow is used to manage the machine learning experiment lifecycle.

Implementation includes:
- Experiment tracking.
- Model performance metrics.
- Model artifact management.
- Model registration.
- Model version management.
- Champion model alias for production model loading.

The FastAPI application loads the registered Champion model from MLflow Model Registry.

### DVC — Data and Pipeline Versioning

DVC supports machine learning data and pipeline versioning.

It helps maintain reproducibility and track changes in the data and pipeline stages.

### Docker and Docker Compose

Docker packages the application and supporting services into containers.

Docker Compose coordinates the following services:

| Service | Purpose | Host Port |
|---|---|---:|
| FastAPI | ML prediction service | 8083 |
| MLflow | Experiment tracking and model registry | 5000 |
| Prometheus | Metrics collection | 9090 |
| Grafana | Monitoring dashboards | 3000 |

The API communicates with MLflow through the internal Docker service address.

### CI/CD — GitHub Actions

GitHub Actions automates project validation and CI/CD workflows.

The project uses automated workflows for testing and build-related quality checks.

### Monitoring — Prometheus and Grafana

Prometheus collects application metrics exposed by FastAPI.

Grafana provides dashboards for observing application behavior and monitoring metrics.

The Prometheus configuration uses a 15-second scrape interval and a 15-day data retention period.

### Data Drift — Evidently AI

Evidently AI is used to explore and generate data-drift reports.

This supports the analysis of changes between reference data and incoming data distributions.

---

## Project Structure

```text
Banking-Customer-Churn/
│
├── .github/
│   └── workflows/
│
├── .dvc/
│
├── api/
│   ├── schemas/
│   │   └── prediction.py
│   │
│   ├── services/
│   │   ├── model_loader.py
│   │   └── prediction_logger.py
│   │
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_latency.py
│   │   ├── test_model_loader.py
│   │   ├── test_prediction.py
│   │   └── test_schemas.py
│   │
│   ├── config.py
│   └── main.py
│
├── artifacts/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
├── experiments/
├── monitoring/
│   └── prometheus.yml
│
├── notebooks/
├── reports/
├── src/
├── static/
├── templates/
├── tests/
│
├── app.py
├── predict.py
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── dvc.lock
├── params.yaml
│
├── requirements.txt
├── requirements-api.txt
├── requirements-ci.txt
│
├── .env.example
├── .gitignore
├── README.md
└── LEARNINGS.md
```

*This is a representative project structure. Local runtime files, databases, and generated artifacts may not be included in Git.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Zafeerxyz/Banking-Customer-Churn.git

cd Banking-Customer-Churn
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

For API-related dependencies:

```bash
pip install -r requirements-api.txt
```

### 4. Configure Environment Variables

Create a `.env` file using `.env.example` as a reference.

Configure the required MLflow and application settings.

Do not commit `.env` files or credentials to GitHub.

---

## Running the Applications

### Flask Web Application

The Flask application provides the customer-facing prediction interface.

Run:

```bash
python app.py
```

If running alongside the Docker Compose stack, configure Flask to use port `5001`, because MLflow already uses host port `5000`.

Access:

```text
http://localhost:5001
```

### FastAPI Service

The recommended way to run the FastAPI service is through Docker Compose.

For standalone local execution, install all API dependencies first, including `prometheus-fastapi-instrumentator`.

Run:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Access the interactive API documentation:

```text
http://localhost:8000/docs
```

---

## Docker Deployment

The Docker Compose configuration runs four services:

- FastAPI
- MLflow
- Prometheus
- Grafana

### Build and Start Services

```bash
docker compose up -d --build
```

### Check Running Containers

```bash
docker compose ps
```

### View API Logs

```bash
docker compose logs -f api
```

### View MLflow Logs

```bash
docker compose logs -f mlflow
```

### Stop Services

```bash
docker compose down
```

This command stops and removes the Compose containers and network while preserving named volumes and host-mounted data.

### Service URLs

| Service | URL |
|---|---|
| FastAPI Swagger UI | http://localhost:8083/docs |
| FastAPI Metrics | http://localhost:8083/metrics |
| FastAPI Health | http://localhost:8083/health |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

---

## Testing

Run the project test suite:

```bash
pytest
```

Run tests with detailed output:

```bash
pytest -v
```

Run API-specific tests:

```bash
pytest api/tests/ -v
```

---

## Monitoring and Observability

The FastAPI service exposes Prometheus metrics through:

```text
http://localhost:8083/metrics
```

The monitoring stack includes:

- Request metrics.
- API request logging.
- Request ID tracking.
- Prediction latency logging.
- Model readiness information.
- Grafana dashboards.

The API also records prediction information, including the prediction result, churn probability, decision threshold, model version, and latency.

---

## Future Improvements

- Automated model retraining and promotion.
- Advanced model drift monitoring.
- Kubernetes-based deployment and scaling.
- Automated model-quality validation.
- Improved production alerting and observability.
- Cloud deployment with automated rollback.

---

## Author

**Mohammed Zafeer**

Machine Learning | MLOps | Data Science

GitHub: [Zafeerxyz](https://github.com/Zafeerxyz)

---

*This project demonstrates the development and operationalization of a machine learning application using practical ML and MLOps engineering practices.*