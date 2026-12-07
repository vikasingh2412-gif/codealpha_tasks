# TASK 4: Sales Prediction using Python
# Put sales.csv in the same folder as this script.
# Run: python task4_sales_prediction.py

import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FILE = "sales.csv"
df = pd.read_csv(FILE)
df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]
df = df.drop_duplicates().copy()

def find_column(candidates):
    lookup = {column.lower().strip(): column for column in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    for column in df.columns:
        if any(name.lower() in column.lower() for name in candidates):
            return column
    return None

# Detect a likely sales/revenue target column.
target = find_column(["Sales", "Total Sales", "Revenue", "Units Sold", "Sales Amount"])
if target is None:
    raise ValueError(
        "Could not identify the sales target column. "
        f"Available columns: {list(df.columns)}. "
        "Add your target column name to the candidate list in find_column()."
    )

# Convert columns that contain mostly numeric values.
for column in df.columns:
    if column != target:
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.notna().mean() >= 0.80:
            df[column] = converted

df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target]).copy()

# Remove identifiers, which usually do not help predict sales.
id_cols = [
    column for column in df.columns
    if column.lower() in ["id", "row_id", "customer_id", "order_id"]
]
df = df.drop(columns=id_cols, errors="ignore")
X = df.drop(columns=[target])
y = df[target]
if X.shape[1] == 0:
    raise ValueError("No feature columns remain after selecting the target.")

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()
transformers = []
if numeric_features:
    transformers.append(("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), numeric_features))
if categorical_features:
    transformers.append(("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical_features))
preprocessor = ColumnTransformer(transformers)

# Train and evaluate the regression model.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=300, random_state=42)),
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)
print("Dataset shape:", df.shape)
print("Columns used as features:", list(X.columns))
print(f"\nMAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R-squared: {r2:.3f}")

# Plot actual sales against model predictions.
plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=predictions)
low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())
plt.plot([low, high], [low, high], linestyle="--", color="red")
plt.xlabel("Actual sales")
plt.ylabel("Predicted sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.savefig("task4_actual_vs_predicted.png", dpi=150)
plt.show()

# Plot sales against advertising-related numeric features if present.
ad_cols = [
    column for column in numeric_features
    if any(term in column.lower() for term in
           ["advert", "marketing", "facebook", "instagram", "google", "tv", "radio"])
]
if ad_cols:
    for column in ad_cols:
        plt.figure(figsize=(7, 5))
        sns.regplot(data=df, x=column, y=target, scatter_kws={"alpha": 0.6})
        plt.title(f"{target} vs {column}")
        plt.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", column).strip("_")
        plt.savefig(f"task4_{safe_name}_vs_sales.png", dpi=150)
        plt.show()
else:
    print("\nNo clearly named advertising-spend column found.")

print("\nConclusion:")
print("- The model predicts sales using the available dataset features.")
print("- MAE and RMSE measure prediction error; R-squared measures explained variation.")
print("- Spend-versus-sales plots show association, not proof of causation.")
