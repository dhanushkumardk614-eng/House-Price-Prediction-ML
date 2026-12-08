import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


def main():
    dataset_path = "dataset/california_housing.csv"
    model_dir = "model"
    model_path = os.path.join(model_dir, "linear_regression_model.pkl")
    target_column = "MedHouseVal"

    try:
        # ---------------------------------------------------------
        # Step 1: Load the California Housing CSV dataset
        # ---------------------------------------------------------
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                f"Dataset file not found at '{dataset_path}'. "
                "Please run download_dataset.py first."
            )

        df = pd.read_csv(dataset_path)
        if df.empty:
            raise ValueError("The loaded dataset is empty.")

        print(f"1. Loaded dataset from '{dataset_path}' with shape {df.shape}.")
        print("   Explanation: Pandas loaded the CSV table into memory so we can prepare it for training.\n")

        # ---------------------------------------------------------
        # Step 2: Separate input features (X) and target column (y)
        # ---------------------------------------------------------
        if target_column not in df.columns:
            raise KeyError(
                f"Target column '{target_column}' was not found in the dataset. "
                f"Available columns: {df.columns.tolist()}"
            )

        if df.isnull().any().any():
            raise ValueError(
                "Dataset contains missing values. Please clean or impute them before training."
            )

        X = df.drop(columns=[target_column])
        y = df[target_column]

        print(f"2. Separated features (X: {X.shape[1]} columns) and target (y: '{target_column}').")
        print("   Explanation: X holds the input clues (like income and house age), and y holds the house price we want to predict.\n")

        # ---------------------------------------------------------
        # Step 3: Split into 80% training and 20% testing data
        # ---------------------------------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print("3. Split the dataset into 80% training and 20% testing sets (random_state=42).")
        print(f"   Training records : {len(X_train)}")
        print(f"   Testing records  : {len(X_test)}")
        print("   Explanation: The model learns patterns from the training data, and we hold back the testing data to check how well it performs on unseen homes.\n")

        # ---------------------------------------------------------
        # Step 4: Create and train the Linear Regression model
        # ---------------------------------------------------------
        model = LinearRegression()
        model.fit(X_train, y_train)

        print("4. Created and trained the LinearRegression model using model.fit().")
        print("   Explanation: Linear Regression finds the best straight-line formula relating the 8 housing features to the house price.\n")

        # ---------------------------------------------------------
        # Step 5: Predict house prices on the test set
        # ---------------------------------------------------------
        y_pred = model.predict(X_test)

        print("5. Predicted house prices for the test set using model.predict().")
        print("   Explanation: The trained model now estimates house values for the 20% test neighborhoods it has never seen.\n")

        # ---------------------------------------------------------
        # Step 6: Display the first 10 actual vs. predicted prices
        # ---------------------------------------------------------
        comparison = pd.DataFrame(
            {
                "Actual (100k USD)": np.round(y_test.values[:10], 4),
                "Predicted (100k USD)": np.round(y_pred[:10], 4),
                "Actual ($)": [f"${val * 100000:,.0f}" for val in y_test.values[:10]],
                "Predicted ($)": [f"${val * 100000:,.0f}" for val in y_pred[:10]],
            }
        )

        print("6. First 10 Actual vs. Predicted House Prices:")
        print(comparison.to_string(index=True))
        print("   Explanation: Comparing real prices against predictions helps us quickly see how close the model's estimates are.\n")

        # ---------------------------------------------------------
        # Step 7: Save the trained model using joblib
        # ---------------------------------------------------------
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, model_path)

        print(f"7. Saved the trained model to '{model_path}'.")
        print("   Explanation: Saving the model lets us reuse it later to predict prices without retraining from scratch.")

    except FileNotFoundError as err:
        print(f"File Error: {err}", file=sys.stderr)
        sys.exit(1)
    except (KeyError, ValueError) as err:
        print(f"Data Error: {err}", file=sys.stderr)
        sys.exit(1)
    except OSError as err:
        print(f"Disk/Save Error: Could not save model to '{model_path}': {err}", file=sys.stderr)
        sys.exit(1)
    except Exception as err:
        print(f"Unexpected Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
