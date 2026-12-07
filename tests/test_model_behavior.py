import joblib
import pandas as pd
import pytest

MODEL_PATH = "artifacts/dvc_baseline_model.joblib"
TEST_DATA_PATH = "data/processed/test.csv"


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_data():
    data = pd.read_csv(TEST_DATA_PATH)
    return data.drop(columns=["Exited"]).head(5)


def test_customer_id_invariance(model, sample_data):
    """Changing identifiers must not affect predictions."""
    original = sample_data.copy()

    modified = sample_data.copy()
    modified["CustomerId"] = range(100000, 100000 + len(modified))
    modified["RowNumber"] = range(1, len(modified) + 1)
    modified["Surname"] = "TestCustomer"

    original_predictions = model.predict(original)
    modified_predictions = model.predict(modified)

    assert (original_predictions == modified_predictions).all()


def test_row_order_invariance(model, sample_data):
    """Reordering records must only reorder their predictions."""
    original = model.predict_proba(sample_data)[:, 1]

    reversed_data = sample_data.iloc[::-1]
    reversed_predictions = model.predict_proba(reversed_data)[:, 1]

    assert reversed_predictions == pytest.approx(original[::-1])


def test_unknown_category_robustness(model, sample_data):
    """An unseen category should not crash inference."""
    modified = sample_data.copy()
    modified.loc[modified.index[0], "Geography"] = "Atlantis"

    predictions = model.predict(modified)
    probabilities = model.predict_proba(modified)

    assert len(predictions) == len(modified)
    assert probabilities.shape == (len(modified), 2)
    assert set(predictions).issubset({0, 1})


def test_golden_set_predictions(model, sample_data):
    """Known records should retain their reference predictions."""
    expected_predictions = [0, 0, 0, 0, 0]
    expected_probabilities = [
        0.142497,
        0.127250,
        0.045301,
        0.171550,
        0.031254,
    ]

    actual_predictions = model.predict(sample_data)
    actual_probabilities = model.predict_proba(sample_data)[:, 1]

    assert actual_predictions.tolist() == expected_predictions
    assert actual_probabilities == pytest.approx(
        expected_probabilities,
        abs=0.000001,
    )
