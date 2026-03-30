import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Create synthetic customer dataset
np.random.seed(42)

data = pd.DataFrame({
    "customer_id": range(1, 201),
    "annual_income": np.random.randint(20000, 120000, 200),
    "spending_score": np.random.randint(1, 100, 200)
})

# Features for clustering
X = data[["annual_income", "spending_score"]]

# KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
data["cluster"] = kmeans.fit_predict(X)

# Plot clusters
plt.figure(figsize=(8,6))
scatter = plt.scatter(
    data["annual_income"], 
    data["spending_score"], 
    c=data["cluster"], 
    cmap="viridis"
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation (K-Means)")
plt.colorbar(scatter, label="Cluster")
plt.show()

# Cluster summary
print(data.groupby("cluster").mean())
