import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Load the dataset
df = pd.read_csv('Mall_Customers.csv')
X = df.iloc[:, [3, 4]].values

# 2. Perform Clustering
# We use 5 clusters based on the Elbow Method
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

# 3. Add Cluster Labels to the Data
# This maps the cluster number (0-4) to a readable name
df['Cluster_ID'] = y_kmeans
cluster_names = {
    0: 'Standard', 
    1: 'Careful', 
    2: 'Sensible', 
    3: 'Careless', 
    4: 'Target'
}
df['Cluster_Label'] = df['Cluster_ID'].map(cluster_names)

# 4. VISUALIZATION (Side-by-Side Plot)
plt.figure(figsize=(18, 7))

# Plot 1: Elbow Method
plt.subplot(1, 2, 1)
wcss = []
for i in range(1, 11):
    kmeans_temp = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans_temp.fit(X)
    wcss.append(kmeans_temp.inertia_)
plt.plot(range(1, 11), wcss, marker='o')
plt.title('The Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')

# Plot 2: Customer Segments
plt.subplot(1, 2, 2)
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
labels = ['Standard', 'Careful', 'Sensible', 'Careless', 'Target']

for i in range(5):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1], s=100, c=colors[i], label=labels[i])

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='yellow', label='Centroids')
plt.title('Customer Segments')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()

plt.show()

# 5. OUTPUT: Print the "Box" of Values
print("\n" + "="*60)
print("           CUSTOMER SEGMENTATION RESULTS (First 10 Customers)       ")
print("="*60)
# formatting the output to look like a neat box
print(df[['CustomerID', 'Annual Income (k$)', 'Spending Score (1-100)', 'Cluster_Label']].head(10).to_string(index=False))
print("="*60)
print("\nComplete data saved to 'Clustered_Customers.csv'")
df.to_csv('Clustered_Customers.csv', index=False)