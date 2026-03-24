# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

# Step 2: Load Dataset
df = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only useful columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

print("Dataset Preview:")
print(df.head())

# Step 3: Encode Labels
le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])  # spam=1, ham=0

# Step 4: Visualization

# Spam vs Ham Distribution
plt.figure()
df['label'].value_counts().plot(kind='bar')
plt.title("Spam vs Ham Distribution")
plt.xlabel("Label (0 = Ham, 1 = Spam)")
plt.ylabel("Count")
plt.show()

# Message Length Distribution
df['length'] = df['message'].apply(len)

plt.figure()
sns.histplot(df['length'], bins=50)
plt.title("Message Length Distribution")
plt.show()

# Step 5: Text Cleaning Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df['message'] = df['message'].apply(clean_text)

# Step 6: TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)

X = vectorizer.fit_transform(df['message'])
y = df['label']

# Step 7: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================
# 🤖 SVM MODEL
# ============================

# Step 8: Train SVM
svm = SVC(kernel='linear')
svm.fit(X_train, y_train)

# Step 9: Predictions
y_pred = svm.predict(X_test)

# Step 10: Evaluation
print("\n--- SVM Model Performance ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot()
plt.title("Confusion Matrix")
plt.show()

# ============================
# 📊 MOST IMPORTANT WORDS
# ============================

feature_names = vectorizer.get_feature_names_out()
coefficients = svm.coef_.toarray()[0]

top_indices = np.argsort(coefficients)[-10:]

plt.figure()
plt.barh(range(len(top_indices)), coefficients[top_indices])
plt.yticks(range(len(top_indices)), feature_names[top_indices])
plt.title("Top Important Words (Spam Indicators)")
plt.show()

# ============================
# 🔧 HYPERPARAMETER TUNING
# ============================

param_grid = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train, y_train)

print("\nBest Parameters:", grid.best_params_)

# Step 15: Train Best Model
best_svm = grid.best_estimator_
y_pred_best = best_svm.predict(X_test)

print("\n--- Tuned SVM Performance ---")
print("Accuracy:", accuracy_score(y_test, y_pred_best))
print("Precision:", precision_score(y_test, y_pred_best))
print("Recall:", recall_score(y_test, y_pred_best))
print("F1 Score:", f1_score(y_test, y_pred_best))

# Confusion Matrix (Tuned)
cm_best = confusion_matrix(y_test, y_pred_best)
ConfusionMatrixDisplay(cm_best).plot()
plt.title("Confusion Matrix (Tuned Model)")
plt.show()