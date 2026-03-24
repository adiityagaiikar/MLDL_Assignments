# Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load Dataset
data = pd.read_csv("insurance.csv")

# Display first 5 rows
print("Dataset Preview:")
print(data.head())

# Step 3: Explore Dataset

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Summary statistics
print("\nStatistical Summary:")
print(data.describe())

# Distribution of charges
plt.figure(figsize=(8,5))
sns.histplot(data['charges'], kde=True)
plt.title("Distribution of Insurance Charges")
plt.show()

# Step 4: Encode Categorical Variables
data_encoded = pd.get_dummies(data, drop_first=True)

print("\nEncoded Data Preview:")
print(data_encoded.head())

# Step 5: Separate Features and Target
X = data_encoded.drop("charges", axis=1)
y = data_encoded["charges"]

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 8: Make Predictions
y_pred = model.predict(X_test)

# Step 9: Evaluate Model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"Mean Squared Error (MSE): {mse}")
print(f"R² Score: {r2}")

# Step 10: Visualization - Actual vs Predicted
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linewidth=2)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Insurance Charges")
plt.show()

# Step 11: Coefficient Analysis
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])

print("\nFeature Coefficients:")
print(coeff_df)

# Step 12: Intercept
print("\nModel Intercept:")
print(model.intercept_)