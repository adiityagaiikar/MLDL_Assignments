# ================================
# EXPERIMENT 6: CLUSTERING
# ================================

# Step 1: Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering


# Step 2: Load Dataset
data = pd.read_csv("Mall_Customers.csv")
print("Dataset Preview:")
print(data.head())


# Step 3: Select Features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]


# Step 4: Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ================================
# K-MEANS CLUSTERING
# ================================

# Step 5: Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method for Optimal k")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()


# Step 6: Apply K-Means (k=5)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)


# Step 7: Visualize K-Means Clusters
plt.figure()
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_kmeans)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], marker='X')
plt.title("K-Means Clustering")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.show()


# Step 8: Evaluate K-Means
print("K-Means Silhouette Score:", silhouette_score(X_scaled, y_kmeans))


# ================================
# HIERARCHICAL CLUSTERING
# ================================

# Step 9: Dendrogram
plt.figure(figsize=(10, 5))
Z = linkage(X_scaled, method='ward')
dendrogram(Z)
plt.title("Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()


# Step 10: Apply Hierarchical Clustering
hc = AgglomerativeClustering(n_clusters=5, linkage='ward')
y_hc = hc.fit_predict(X_scaled)


# Step 11: Visualize Hierarchical Clusters
plt.figure()
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_hc)
plt.title("Hierarchical Clustering")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.show()


# Step 12: Evaluate Hierarchical Clustering
print("Hierarchical Silhouette Score:", silhouette_score(X_scaled, y_hc))


# ================================
# Step 13: Comparison Visualization
# ================================

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_kmeans)
plt.title("K-Means Clusters")

plt.subplot(1, 2, 2)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_hc)
plt.title("Hierarchical Clusters")

plt.show()