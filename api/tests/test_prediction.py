from fastapi.testclient import TestClient

from api.main import app
from api.services.model_loader import load_champion_model


def test_golden_customer_prediction():
    model, version = load_champion_model()

    app.state.model = model
    app.state.model_version = version

    customer = {
        "CreditScore": 650,
        "Age": 40,
        "Tenure": 5,
        "Balance": 50000,
        "NumOfProducts": 2,
        "EstimatedSalary": 75000,
        "Satisfaction_Score": 3,
        "Point_Earned": 500,
        "Geography": "France",
        "Gender": "Male",
        "Card_Type": "GOLD",
        "HasCrCard": 1,
        "IsActiveMember": 1,
    }

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/predict",
            json=customer,
        )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 0
    assert result["prediction_label"] == "No Churn"
    assert result["model_version"] == str(version)
    assert result["decision_threshold"] == 0.1
    assert result["churn_probability"] == 0.0545
