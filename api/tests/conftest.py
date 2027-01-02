import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app


class FakeModel:
    """Deterministic model for API tests."""

    def predict_proba(self, data):
        probabilities = np.full(len(data), 0.8)
        return np.column_stack((1 - probabilities, probabilities))


@pytest.fixture
def client(monkeypatch):
    fake_model = FakeModel()

    monkeypatch.setattr(
        "api.main.initialize_database",
        lambda: None,
    )
    monkeypatch.setattr(
        "api.main.load_champion_model",
        lambda: (fake_model, "7"),
    )
    monkeypatch.setattr(
        "api.main.log_prediction",
        lambda **kwargs: None,
    )

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_customer():
    return {
        "CreditScore": 650,
        "Age": 35,
        "Tenure": 5,
        "Balance": 50000.0,
        "NumOfProducts": 2,
        "EstimatedSalary": 60000.0,
        "Satisfaction_Score": 3,
        "Point_Earned": 500,
        "Geography": "France",
        "Gender": "Male",
        "Card_Type": "Gold",
        "HasCrCard": 1,
        "IsActiveMember": 1,
    }
