import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    dataset_path = "dataset/california_housing.csv"
    model_path = "model/linear_regression_model.pkl"
    outputs_dir = "outputs"
    report_path = os.path.join(outputs_dir, "model_evaluation.txt")
    target_column = "MedHouseVal"

    try:
        # ---------------------------------------------------------
        # Step 1: Load the California Housing dataset
        # ---------------------------------------------------------
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                f"Dataset not found at '{dataset_path}'. Please run download_dataset.py first."
            )

        df = pd.read_csv(dataset_path)
        if df.empty:
            raise ValueError("The dataset file is empty.")

        # ---------------------------------------------------------
        # Step 2: Separate input features (X) and target column (y)
        # ---------------------------------------------------------
        if target_column not in df.columns:
            raise KeyError(
                f"Target column '{target_column}' not found in dataset."
            )

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # ---------------------------------------------------------
        # Step 3: Split into 80% training and 20% testing (random_state=42)
        # ---------------------------------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # ---------------------------------------------------------
        # Step 4: Load the previously saved Linear Regression model
        # ---------------------------------------------------------
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Saved model not found at '{model_path}'. Please run train_model.py first."
            )

        model = joblib.load(model_path)

        # ---------------------------------------------------------
        # Step 5: Predict house prices using X_test
        # ---------------------------------------------------------
        y_pred = model.predict(X_test)

        # ---------------------------------------------------------
        # Step 6: Calculate MAE, RMSE, and R2 Score
        # ---------------------------------------------------------
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # ---------------------------------------------------------
        # Step 7: Build evaluation summary in simple English
        # ---------------------------------------------------------
        evaluation_report = "\n".join(
            [
                "============================================================",
                "California Housing - Linear Regression Model Evaluation",
                "============================================================",
                f"Model evaluated : {model_path}",
                f"Test records    : {len(X_test)}",
                "",
                "Evaluation Metrics:",
                f"1. Mean Absolute Error (MAE)       : {mae:.4f} (${mae * 100000:,.2f})",
                f"2. Root Mean Squared Error (RMSE)  : {rmse:.4f} (${rmse * 100000:,.2f})",
                f"3. R-squared (R2) Score            : {r2:.4f} ({r2 * 100:.2f}%)",
                "",
                "What These Results Mean (Simple English):",
                "- MAE: On average, our model's prediction is off by about "
                f"{mae:.4f} units (${mae * 100000:,.2f}) from the real house price.",
                "- RMSE: Also measures average error, but gives extra weight to large mistakes. "
                f"Because RMSE (${rmse * 100000:,.2f}) is higher than MAE (${mae * 100000:,.2f}), "
                "some houses have larger prediction errors.",
                f"- R2 Score: The model explains about {r2 * 100:.2f}% of the variation in California "
                "house prices (100% would be a perfect prediction).",
                "============================================================",
            ]
        )

        print(evaluation_report)

        # ---------------------------------------------------------
        # Step 8: Save evaluation results to outputs/model_evaluation.txt
        # ---------------------------------------------------------
        os.makedirs(outputs_dir, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(evaluation_report + "\n")
        print(f"\nSaved evaluation report to: {report_path}")

        # Set a clean visual style for graphs
        sns.set_theme(style="whitegrid")

        # ---------------------------------------------------------
        # Step 9: Create Actual vs. Predicted scatter plot
        # ---------------------------------------------------------
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y_test, y=y_pred, alpha=0.35, s=22, color="steelblue")
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot(
            [min_val, max_val],
            [min_val, max_val],
            color="red",
            linestyle="--",
            linewidth=2,
            label="Perfect Prediction Line",
        )
        plt.title("Actual vs. Predicted House Prices")
        plt.xlabel("Actual House Value (in $100,000s)")
        plt.ylabel("Predicted House Value (in $100,000s)")
        plt.legend()
        plt.tight_layout()

        actual_pred_path = os.path.join(outputs_dir, "actual_vs_predicted.png")
        plt.savefig(actual_pred_path, dpi=150)
        plt.close()
        print(f"Saved Actual vs. Predicted plot to: {actual_pred_path}")

        # ---------------------------------------------------------
        # Step 10: Create Residual plot
        # ---------------------------------------------------------
        residuals = y_test - y_pred

        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y_pred, y=residuals, alpha=0.35, s=22, color="darkorange")
        plt.axhline(0, color="red", linestyle="--", linewidth=2, label="Zero Error Line")
        plt.title("Residual Plot (Prediction Errors)")
        plt.xlabel("Predicted House Value (in $100,000s)")
        plt.ylabel("Residuals (Actual - Predicted, in $100,000s)")
        plt.legend()
        plt.tight_layout()

        residual_path = os.path.join(outputs_dir, "residual_plot.png")
        plt.savefig(residual_path, dpi=150)
        plt.close()
        print(f"Saved Residual plot to: {residual_path}")

    except FileNotFoundError as err:
        print(f"File Error: {err}", file=sys.stderr)
        sys.exit(1)
    except (KeyError, ValueError) as err:
        print(f"Data Error: {err}", file=sys.stderr)
        sys.exit(1)
    except OSError as err:
        print(f"Save Error: {err}", file=sys.stderr)
        sys.exit(1)
    except Exception as err:
        print(f"Unexpected Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
