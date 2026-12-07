# TASK 1: Iris Flower Classification
# Run: python task1_iris_classification.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# Load the built-in Iris dataset
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target

df = X.copy()
df["species"] = y.map(dict(enumerate(iris.target_names)))
print("First five records:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# Split into training and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Train and compare two models
models = {
    "K-Nearest Neighbors": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5)),
    ]),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

best_name, best_model, best_accuracy = None, None, -1
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"\n{name} accuracy: {accuracy:.2%}")
    print(classification_report(y_test, predictions, target_names=iris.target_names))
    if accuracy > best_accuracy:
        best_name, best_model, best_accuracy = name, model, accuracy

# Save a confusion matrix for the best model
print(f"\nBest model: {best_name} ({best_accuracy:.2%})")
predictions = best_model.predict(X_test)
ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, display_labels=iris.target_names, cmap="Blues"
)
plt.title(f"Iris Classification - {best_name}")
plt.tight_layout()
plt.savefig("task1_confusion_matrix.png", dpi=150)
plt.show()

# Predict the species for an example flower
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)
predicted_species = iris.target_names[best_model.predict(sample)[0]]
print("\nExample flower measurements:", sample.iloc[0].to_dict())
print("Predicted species:", predicted_species)
