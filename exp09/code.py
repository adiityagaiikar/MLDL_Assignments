# ==========================================
# EXPERIMENT: RNN / LSTM - IMDB CLASSIFICATION
# ==========================================

# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import datasets, layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import confusion_matrix, classification_report


# Step 2: Load Dataset (IMDB - Automatic)
(X_train, y_train), (X_test, y_test) = datasets.imdb.load_data(num_words=10000)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Step 3: Data Preprocessing (Padding)
max_len = 200

X_train = pad_sequences(X_train, maxlen=max_len)
X_test = pad_sequences(X_test, maxlen=max_len)


# Step 4: Build LSTM Model
model = models.Sequential()

# Embedding Layer
model.add(layers.Embedding(input_dim=10000, output_dim=128, input_length=max_len))

# LSTM Layer
model.add(layers.LSTM(64))

# Dropout Layer
model.add(layers.Dropout(0.3))

# Dense Layer
model.add(layers.Dense(32, activation='relu'))

# Output Layer (Binary Classification)
model.add(layers.Dense(1, activation='sigmoid'))


# Step 5: Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# Step 6: Train Model
history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=64,
    validation_data=(X_test, y_test)
)


# Step 7: Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test)
print("\nTest Accuracy:", accuracy)


# Step 8: Predictions
y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5)


# Step 9: Performance Evaluation
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_classes))


# Step 10: Confusion Matrix
cm = confusion_matrix(y_test, y_pred_classes)
print("\nConfusion Matrix:\n", cm)


# Step 11: Plot Learning Curves

# Accuracy Graph
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

# Loss Graph
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.show()


# Step 12: Sample Prediction
print("\nSample Prediction:")
print("Predicted:", "Positive" if y_pred_classes[0] else "Negative")
print("Actual:", "Positive" if y_test[0] else "Negative")