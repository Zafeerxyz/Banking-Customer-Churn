import time


def test_prediction_latency_smoke(client, valid_customer):
    start_time = time.perf_counter()

    response = client.post(
        "/api/v1/predict",
        json=valid_customer,
    )

    latency_ms = (time.perf_counter() - start_time) * 1000

    assert response.status_code == 200
    assert latency_ms < 2000
