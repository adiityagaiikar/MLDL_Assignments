# Step 1: Import Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load Dataset
df = pd.read_csv("insurance.csv")

print("Dataset Preview:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# Step 3: Data Preprocessing (One-Hot Encoding)
df = pd.get_dummies(df, drop_first=True)

print("\nEncoded Dataset:")
print(df.head())

# Step 4: Define Features and Target
X = df.drop("charges", axis=1)
y = df["charges"]

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==============================
# 1) Multiple Linear Regression
# ==============================
mlr = LinearRegression()
mlr.fit(X_train, y_train)

y_pred_mlr = mlr.predict(X_test)

print("\n--- Multiple Linear Regression ---")
print("MSE:", mean_squared_error(y_test, y_pred_mlr))
print("R2 Score:", r2_score(y_test, y_pred_mlr))

# Graph
plt.figure()
plt.scatter(y_test, y_pred_mlr, alpha=0.5)
plt.title("MLR: Actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()

# ==============================
# 2) Ridge Regression
# ==============================
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

y_pred_ridge = ridge.predict(X_test)

print("\n--- Ridge Regression ---")
print("MSE:", mean_squared_error(y_test, y_pred_ridge))
print("R2 Score:", r2_score(y_test, y_pred_ridge))

# Graph
plt.figure()
plt.scatter(y_test, y_pred_ridge, alpha=0.5)
plt.title("Ridge: Actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()

# ==============================
# 3) Lasso Regression
# ==============================
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)

y_pred_lasso = lasso.predict(X_test)

print("\n--- Lasso Regression ---")
print("MSE:", mean_squared_error(y_test, y_pred_lasso))
print("R2 Score:", r2_score(y_test, y_pred_lasso))

# Graph
plt.figure()
plt.scatter(y_test, y_pred_lasso, alpha=0.5)
plt.title("Lasso: Actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()

# ==============================
# Step 7: Compare Coefficients
# ==============================
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "MLR": mlr.coef_,
    "Ridge": ridge.coef_,
    "Lasso": lasso.coef_
})

print("\n--- Coefficient Comparison ---")
print(coefficients)

# ==============================
# Step 8: Compare R2 Scores
# ==============================
models = ["MLR", "Ridge", "Lasso"]
r2_scores = [
    r2_score(y_test, y_pred_mlr),
    r2_score(y_test, y_pred_ridge),
    r2_score(y_test, y_pred_lasso)
]

plt.figure()
plt.bar(models, r2_scores)
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.title("Model Comparison")
plt.show()