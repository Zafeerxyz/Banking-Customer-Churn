import pandera.pandas as pa
from pandera.pandas import Check

# Validate the original raw customer dataset.
customer_schema = pa.DataFrameSchema(
    {
        "RowNumber": pa.Column(int, nullable=False),
        "CustomerId": pa.Column(int, nullable=False),
        "Surname": pa.Column(str, nullable=False),
        "CreditScore": pa.Column(float, nullable=True),
        "Geography": pa.Column(
            str,
            checks=Check.isin(["France", "Germany", "Spain"]),
            nullable=True,
        ),
        "Gender": pa.Column(
            str,
            checks=Check.isin(["Female", "Male"]),
            nullable=True,
        ),
        "Age": pa.Column(float, nullable=True),
        "Tenure": pa.Column(float, nullable=True),
        "Balance": pa.Column(float, nullable=True),
        "NumOfProducts": pa.Column(
            int,
            checks=Check.isin([1, 2, 3, 4, 9]),
            nullable=False,
        ),
        "HasCrCard": pa.Column(int, checks=Check.isin([0, 1]), nullable=False),
        "IsActiveMember": pa.Column(int, checks=Check.isin([0, 1]), nullable=False),
        "EstimatedSalary": pa.Column(float, nullable=True),
        "Exited": pa.Column(int, checks=Check.isin([0, 1]), nullable=False),
        "Complain": pa.Column(int, checks=Check.isin([0, 1]), nullable=False),
        "Satisfaction_Score": pa.Column(float, nullable=True),
        "Card_Type": pa.Column(
            str,
            checks=Check.isin(["Diamond", "Gold", "Platinum", "Silver"]),
            nullable=True,
        ),
        "Point_Earned": pa.Column(float, nullable=True),
    },
    strict=True,
    coerce=True,
)


def validate_customer_data(data):
    """Validate the raw customer DataFrame."""
    return customer_schema.validate(data, lazy=True)
