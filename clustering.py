import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 1. Load the dataset
df = pd.read_csv('Mall_Customers.csv')
X = df.iloc[:, [3, 4]].values

# Create a single figure with 2 subplots (side-by-side)
plt.figure(figsize=(18, 7))

# --- Subplot 1: The Elbow Method ---
plt.subplot(1, 2, 1)  # (1 row, 2 columns, 1st plot)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')

# --- Subplot 2: Customer Clusters ---
plt.subplot(1, 2, 2)  # (1 row, 2 columns, 2nd plot)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Define colors and labels for the 5 clusters
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
labels = ['Standard', 'Careful', 'Sensible', 'Careless', 'Target']

for i in range(5):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1],
                s=100, c=colors[i], label=labels[i])

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[
            :, 1], s=300, c='yellow', label='Centroids')
plt.title('Customer Segments')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()

plt.show()
