# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

# Step 2: Load Dataset
# Replace with your dataset file name
df = pd.read_csv("Training.csv")

print("Dataset Preview:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# Step 3: Handle Missing Values (if any)
df = df.dropna()

# Step 4: Encode Categorical Features
# Convert all categorical columns to numeric
df = pd.get_dummies(df, drop_first=True)

# Step 5: Split Features & Target
# Assume last column is target (medicine)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Step 6: Encode Target (if not numeric)
le = LabelEncoder()
y = le.fit_transform(y)

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================
# 📊 VISUALIZATION
# ============================

# Class Distribution
plt.figure()
pd.Series(y).value_counts().plot(kind='bar')
plt.title("Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Count")
plt.show()

# ============================
# 🌳 DECISION TREE
# ============================

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("\n--- Decision Tree ---")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Precision:", precision_score(y_test, y_pred_dt, average='weighted'))
print("Recall:", recall_score(y_test, y_pred_dt, average='weighted'))
print("F1 Score:", f1_score(y_test, y_pred_dt, average='weighted'))

# Confusion Matrix
cm_dt = confusion_matrix(y_test, y_pred_dt)
ConfusionMatrixDisplay(cm_dt).plot()
plt.title("Decision Tree Confusion Matrix")
plt.show()

# Feature Importance
plt.figure()
importances_dt = dt.feature_importances_
indices = np.argsort(importances_dt)[-10:]
plt.barh(range(len(indices)), importances_dt[indices])
plt.yticks(range(len(indices)), X.columns[indices])
plt.title("Decision Tree Feature Importance")
plt.show()

# ============================
# 🌲 RANDOM FOREST
# ============================

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf, average='weighted'))
print("Recall:", recall_score(y_test, y_pred_rf, average='weighted'))
print("F1 Score:", f1_score(y_test, y_pred_rf, average='weighted'))

# Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
ConfusionMatrixDisplay(cm_rf).plot()
plt.title("Random Forest Confusion Matrix")
plt.show()

# Feature Importance
plt.figure()
importances_rf = rf.feature_importances_
indices = np.argsort(importances_rf)[-10:]
plt.barh(range(len(indices)), importances_rf[indices])
plt.yticks(range(len(indices)), X.columns[indices])
plt.title("Random Forest Feature Importance")
plt.show()

# ============================
# 🔧 HYPERPARAMETER TUNING
# ============================

# Decision Tree Tuning
dt_params = {
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"]
}

grid_dt = GridSearchCV(DecisionTreeClassifier(), dt_params, cv=5)
grid_dt.fit(X_train, y_train)

print("\nBest Decision Tree Params:", grid_dt.best_params_)

# Random Forest Tuning
rf_params = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", "log2"]
}

grid_rf = GridSearchCV(RandomForestClassifier(), rf_params, cv=5)
grid_rf.fit(X_train, y_train)

print("Best Random Forest Params:", grid_rf.best_params_)

# ============================
# 📊 FINAL COMPARISON
# ============================

models = ["Decision Tree", "Random Forest"]
accuracies = [
    accuracy_score(y_test, y_pred_dt),
    accuracy_score(y_test, y_pred_rf)
]

plt.figure()
plt.bar(models, accuracies)
plt.title("Model Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()