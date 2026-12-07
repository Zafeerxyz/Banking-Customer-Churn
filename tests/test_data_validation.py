import pandas as pd
import pandera.pandas as pa
import pytest

from src.data_validation import validate_customer_data


def test_raw_customer_data_passes_validation():
    df = pd.read_csv("data/raw/Customer_Churn.csv")

    validated_df = validate_customer_data(df)

    assert validated_df.shape == df.shape


def test_invalid_geography_fails_validation():
    df = pd.read_csv("data/raw/Customer_Churn.csv")
    df.loc[0, "Geography"] = "InvalidCountry"

    with pytest.raises(pa.errors.SchemaErrors):
        validate_customer_data(df)
