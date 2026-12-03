import pytest
from pydantic import ValidationError

from api.schemas.prediction import CustomerPredictionRequest

VALID_CUSTOMER = {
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


def test_valid_customer_schema():
    customer = CustomerPredictionRequest(**VALID_CUSTOMER)

    assert customer.Age == 40
    assert customer.CreditScore == 650


@pytest.mark.parametrize(
    "field,value",
    [
        ("Age", -5),
        ("CreditScore", -100),
        ("NumOfProducts", 0),
        ("HasCrCard", 2),
        ("IsActiveMember", -1),
    ],
)
def test_invalid_customer_values(field, value):
    customer_data = VALID_CUSTOMER.copy()
    customer_data[field] = value

    with pytest.raises(ValidationError):
        CustomerPredictionRequest(**customer_data)


def test_missing_required_field():
    customer_data = VALID_CUSTOMER.copy()
    del customer_data["CreditScore"]

    with pytest.raises(ValidationError):
        CustomerPredictionRequest(**customer_data)
