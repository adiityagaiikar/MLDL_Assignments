# ==========================================
# EXPERIMENT 7: ANN - CUSTOMER CHURN PREDICTION
# ==========================================



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


# Step 2: Load Dataset
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset Preview:")
print(data.head())


# Step 3: Data Preprocessing

# Remove unnecessary column
data.drop('customerID', axis=1, inplace=True)

# Handle missing values
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data['TotalCharges'].fillna(data['TotalCharges'].mean(), inplace=True)

# Encode categorical variables
le = LabelEncoder()
for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = le.fit_transform(data[column])


# Step 4: Split Features & Target
X = data.drop('Churn', axis=1)
y = data['Churn']


# Step 5: Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# Step 7: Build ANN Model
model = Sequential()

# Input + Hidden Layers
model.add(Dense(units=32, activation='relu', input_dim=X_train.shape[1]))
model.add(Dense(units=16, activation='relu'))
model.add(Dropout(0.3))  # Prevent overfitting

# Output Layer
model.add(Dense(units=1, activation='sigmoid'))


# Step 8: Compile Model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


# Step 9: Train Model
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)


# Step 10: Predictions
y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5)


# Step 11: Performance Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Step 12: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)


# Step 13: Plot Learning Curve

# Accuracy Plot
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])
plt.show()

# Loss Plot
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.show()