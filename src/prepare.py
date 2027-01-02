from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data_validation import validate_customer_data
from src.preprocessing import clean_data


def main():

    # 1. Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # 2. Load original dataset
    df = pd.read_csv(params["data"]["path"])

    # 3. Validate raw dataset
    df = validate_customer_data(df)

    # 4. Clean dataset
    df = clean_data(df)

    # 5. Remove leakage feature
    if "Complain" in df.columns:
        df = df.drop(columns=["Complain"])

    # 6. Separate features and target
    target = params["data"]["target"]

    X = df.drop(columns=[target])
    y = df[target]

    # 7. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    # 8. Combine features and target
    train_data = X_train.copy()
    train_data[target] = y_train

    test_data = X_test.copy()
    test_data[target] = y_test

    # 9. Create output directory
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 10. Save prepared datasets
    train_data.to_csv(output_dir / "train.csv", index=False)
    test_data.to_csv(output_dir / "test.csv", index=False)

    print("Data preparation completed!")
    print("Training data:", train_data.shape)
    print("Testing data:", test_data.shape)


if __name__ == "__main__":
    main()
