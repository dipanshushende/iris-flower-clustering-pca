# 🌸 Iris Flower Clustering & PCA Web Dashboard

An interactive unsupervised machine learning web application built with **Flask**, **Scikit-Learn**, and **Matplotlib/Seaborn** that segments the classic Iris dataset using **K-Means Clustering ($k=3$)** and **Principal Component Analysis (PCA)**, complete with real-time cluster prediction.

---

## ✨ Key Features

- **Automated Feature Scaling:** Standardizes sepal and petal dimensions ($\mu = 0, \sigma = 1$) via `StandardScaler` prior to distance-based clustering and variance projection.
- **Elbow Method Optimization:** Evaluates Within-Cluster Sum of Squares (WCSS) across $k = 1 \dots 10$ to confirm $k = 3$ as the optimal cluster count.
- **Dimensionality Reduction (PCA):** Projects the 4D feature space onto 2 principal components while retaining **95.80%** of total variance (`PC1`: 72.77%, `PC2`: 23.03%).
- **Ground-Truth Evaluation:** Compares unsupervised cluster assignments against true botanical species labels using cross-tabulation, Silhouette Score (`0.4590`), and Adjusted Rand Index (`0.6201`).
- **Model Persistence & Live Inference:** Serializes the trained scaler, K-Means model, and PCA transformer using `joblib` to power an interactive web form for real-time flower measurement predictions.

---

## 📊 Clustering Results Summary

| True Species | Cluster 0 | Cluster 1 | Cluster 2 | Cluster Alignment |
| :--- | :---: | :---: | :---: | :--- |
| **Iris-setosa** | 0 | **50** | 0 | 100% isolated in Cluster 1 |
| **Iris-versicolor** | **39** | 0 | 11 | 78% grouped in Cluster 0 |
| **Iris-virginica** | 14 | 0 | **36** | 72% grouped in Cluster 2 |

- **Overall Cluster Purity:** `83.33%` (125 / 150 samples aligned)
- **Silhouette Score:** `0.4590`
- **Adjusted Rand Index (ARI):** `0.6201`

---

## 🗂️ Repository Structure

```text
iris-flower-clustering-pca/
├── app.py                  # Flask web server, ML pipeline, plots & live predictor
├── Iris.csv                # Iris flower dataset (150 samples, 4 features)
├── requirements.txt        # Python package dependencies
├── .gitignore              # Ignored cache and temporary model artifacts
└── README.md               # Project documentation
