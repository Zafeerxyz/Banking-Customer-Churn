import time

from fastapi.testclient import TestClient

from api.main import app

CUSTOMER = {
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


def test_prediction_latency_smoke():
    with TestClient(app) as client:
        start_time = time.perf_counter()

        response = client.post(
            "/api/v1/predict",
            json=CUSTOMER,
        )

        elapsed_time = time.perf_counter() - start_time

    assert response.status_code == 200
    assert elapsed_time < 5.0, f"Prediction took too long: {elapsed_time:.2f} seconds"
