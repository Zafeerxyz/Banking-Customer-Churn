import pytest
from pydantic import ValidationError

from api.schemas.prediction import CustomerPredictionRequest


def test_valid_customer_schema(valid_customer):
    customer = CustomerPredictionRequest(**valid_customer)

    assert customer.Age == 35
    assert customer.CreditScore == 650
    assert customer.Geography == "France"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Age", -5),
        ("CreditScore", -100),
        ("NumOfProducts", 0),
        ("HasCrCard", 2),
        ("IsActiveMember", -1),
    ],
)
def test_invalid_customer_values(valid_customer, field, value):
    invalid_customer = valid_customer.copy()
    invalid_customer[field] = value

    with pytest.raises(ValidationError):
        CustomerPredictionRequest(**invalid_customer)


def test_missing_required_field(valid_customer):
    invalid_customer = valid_customer.copy()
    invalid_customer.pop("Age")

    with pytest.raises(ValidationError):
        CustomerPredictionRequest(**invalid_customer)
