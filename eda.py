import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set a clean visual style for all charts and show all columns in console tables
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# Create the outputs folder to store saved graphs
os.makedirs("outputs", exist_ok=True)

# ---------------------------------------------------------
# 1. Load the CSV dataset using Pandas
# ---------------------------------------------------------
dataset_path = "dataset/california_housing.csv"
df = pd.read_csv(dataset_path)
print("1. Dataset loaded successfully from:", dataset_path)
print("Explanation: Pandas read the CSV file into a table (DataFrame) so we can analyze it.\n")

# ---------------------------------------------------------
# 2. Display the first 10 rows
# ---------------------------------------------------------
print("2. First 10 rows of the dataset:")
print(df.head(10))
print("Explanation: Each row represents one California neighborhood block group, showing features like income, house age, and median house price.\n")

# ---------------------------------------------------------
# 3. Display dataset shape
# ---------------------------------------------------------
rows, cols = df.shape
print("3. Dataset Shape (rows, columns):", df.shape)
print(f"Explanation: The dataset has {rows} rows (records) and {cols} columns (features).\n")

# ---------------------------------------------------------
# 4. Display column names
# ---------------------------------------------------------
print("4. Column Names:")
print(df.columns.tolist())
print("Explanation: These are the 8 input features (like MedInc and HouseAge) and the target column MedHouseVal (median house value).\n")

# ---------------------------------------------------------
# 5. Display data types
# ---------------------------------------------------------
print("5. Data Types of each column:")
print(df.dtypes)
print("Explanation: All columns contain decimal numbers (float64), so they are ready for numerical analysis and plotting.\n")

# ---------------------------------------------------------
# 6. Check missing values
# ---------------------------------------------------------
missing_values = df.isnull().sum()
print("6. Missing Values per column:")
print(missing_values)
print("Explanation: Checking for empty or missing cells helps us know if data cleaning is needed. Zero means no missing values.\n")

# ---------------------------------------------------------
# 7. Display statistical summary using describe()
# ---------------------------------------------------------
print("7. Statistical Summary (describe()):")
print(df.describe().round(3))
print("Explanation: describe() shows count, average (mean), spread (std), minimum, percentiles (25%, 50%, 75%), and maximum for every column.\n")

# ---------------------------------------------------------
# 8. Calculate mean, median, minimum, and maximum house prices
# ---------------------------------------------------------
# Note: MedHouseVal is measured in hundreds of thousands of dollars ($100,000s)
mean_price = df["MedHouseVal"].mean()
median_price = df["MedHouseVal"].median()
min_price = df["MedHouseVal"].min()
max_price = df["MedHouseVal"].max()

print("8. House Price Summary (MedHouseVal, in $100,000 units):")
print(f"   Mean (Average) Price : {mean_price:.4f}  (${mean_price * 100000:,.2f})")
print(f"   Median (Middle) Price: {median_price:.4f}  (${median_price * 100000:,.2f})")
print(f"   Minimum Price        : {min_price:.4f}  (${min_price * 100000:,.2f})")
print(f"   Maximum Price        : {max_price:.4f}  (${max_price * 100000:,.2f})")
print("Explanation: The average house value is slightly higher than the median, which happens when expensive homes pull the average up. Notice the maximum is capped at 5.00001 ($500,001).\n")

# ---------------------------------------------------------
# 9. Create a histogram of house prices
# ---------------------------------------------------------
plt.figure(figsize=(9, 5))
sns.histplot(df["MedHouseVal"], bins=40, kde=True, color="steelblue")
plt.title("Distribution of Median House Prices in California")
plt.xlabel("Median House Value (in $100,000s)")
plt.ylabel("Number of Districts")
plt.tight_layout()

hist_path = "outputs/house_price_histogram.png"
plt.savefig(hist_path, dpi=150)
plt.close()
print(f"9. Saved house price histogram to: {hist_path}")
print("Explanation: The histogram shows how house prices are spread out. Most homes cost between $100,000 and $250,000, with a noticeable spike at the $500,000 cap.\n")

# ---------------------------------------------------------
# 10. Create a correlation heatmap
# ---------------------------------------------------------
plt.figure(figsize=(10, 8))
correlation_matrix = df.corr(numeric_only=True)
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap of California Housing Features")
plt.tight_layout()

heatmap_path = "outputs/correlation_heatmap.png"
plt.savefig(heatmap_path, dpi=150)
plt.close()
print(f"10. Saved correlation heatmap to: {heatmap_path}")
print("Explanation: A correlation heatmap shows how strongly each pair of columns moves together (from -1 to +1). MedInc has the strongest positive correlation with MedHouseVal.\n")

# ---------------------------------------------------------
# 11. Create a scatter plot of median income vs. house value
# ---------------------------------------------------------
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="MedInc", y="MedHouseVal", alpha=0.3, s=20, color="teal")
plt.title("Median Income vs. Median House Value")
plt.xlabel("Median Income (in $10,000s)")
plt.ylabel("Median House Value (in $100,000s)")
plt.tight_layout()

scatter_path = "outputs/income_vs_house_value.png"
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"11. Saved scatter plot to: {scatter_path}")
print("Explanation: The scatter plot shows an upward trend—as neighborhood median income increases, house prices generally increase too, until hitting the $500,000 price cap.\n")

print("EDA completed successfully! All graphs are saved in the 'outputs' folder.")
