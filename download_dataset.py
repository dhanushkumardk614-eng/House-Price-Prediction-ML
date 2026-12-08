
import pandas as pd
from sklearn.datasets import fetch_california_housing
import os

# Step 1: Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Step 2: Download California Housing Dataset
print("Downloading California Housing Dataset...")

housing = fetch_california_housing(as_frame=True)

# Step 3: Convert dataset into DataFrame
df = housing.frame

# Step 4: Save dataset as CSV
df.to_csv("dataset/california_housing.csv", index=False)

# Step 5: Display dataset information
print("\nDataset downloaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nDataset saved at: dataset/california_housing.csv")
