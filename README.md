# Customer Segmentation using K-Means Clustering

This project implements a K-Means Clustering algorithm to group customers of a retail store based on their purchase history. The goal is to perform customer segmentation to identify distinct customer groups for targeted marketing.

## 📌 Project Overview
* **Dataset:** Mall_Customers.csv
* **Algorithm:** K-Means Clustering (Unsupervised Learning)
* **Key Metrics:** Annual Income (k$) and Spending Score (1-100)

## ⚙️ Workflow
1.  **Data Preprocessing:** Loaded and inspected the customer dataset.
2.  **Elbow Method:** Used to determine the optimal number of clusters (*k=5*).
3.  **Model Training:** Applied the K-Means algorithm to segment customers.
4.  **Visualization:** plotted the clusters and centroids to visualize the segments (Standard, Careful, Sensible, Careless, Target).

## 🛠️ Technologies Used
* **Python**
* **Libraries:** Pandas, NumPy, Matplotlib, Scikit-learn
