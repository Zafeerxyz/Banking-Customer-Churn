def test_golden_customer_prediction(client, valid_customer):
    response = client.post(
        "/api/v1/predict",
        json=valid_customer,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 1
    assert result["prediction_label"] == "Churn"
    assert result["churn_probability"] == 0.8
    assert result["model_name"] == "Banking-Customer-Churn"
    assert result["model_version"] == "7"


def test_batch_prediction(client, valid_customer):
    response = client.post(
        "/api/v1/predict/batch",
        json={"customers": [valid_customer, valid_customer]},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_customers"] == 2
    assert len(result["results"]) == 2
    assert result["model_version"] == "7"


def test_prediction_returns_request_id(client, valid_customer):
    response = client.post(
        "/api/v1/predict",
        json=valid_customer,
    )

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
