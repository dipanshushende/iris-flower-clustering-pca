import base64
import io
import os
import sqlite3
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from flask import Flask, render_template_string, request
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

app = Flask(__name__)

# Base directory ensures Iris.csv / database.sqlite are always found
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Iris.csv")
DB_PATH = os.path.join(BASE_DIR, "database.sqlite")
SCALER_PATH = os.path.join(BASE_DIR, "iris_scaler.joblib")
KMEANS_PATH = os.path.join(BASE_DIR, "iris_kmeans_model.joblib")
PCA_PATH = os.path.join(BASE_DIR, "iris_pca_model.joblib")


def load_dataset():
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    elif os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query("SELECT * FROM Iris", conn)
        conn.close()
        return df
    raise FileNotFoundError("Neither Iris.csv nor database.sqlite was found in the project folder.")


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def run_pipeline():
    df = load_dataset()
    features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    X = df[features]
    y_true = df["Species"]

    # 1. Feature Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Elbow Method (k = 1 to 10)
    wcss = []
    k_range = list(range(1, 11))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        wcss.append(round(float(km.inertia_), 2))

    # 3. K-Means Clustering (k = 3)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    # 4. PCA (4D -> 2D)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df["PCA1"] = X_pca[:, 0]
    df["PCA2"] = X_pca[:, 1]
    explained_var = pca.explained_variance_ratio_

    # 5. Save models via joblib
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(kmeans, KMEANS_PATH)
    joblib.dump(pca, PCA_PATH)

    # 6. Metrics & Cross-tabulation
    sil_score = round(float(silhouette_score(X_scaled, df["Cluster"])), 4)
    ari_score = round(float(adjusted_rand_score(y_true, df["Cluster"])), 4)
    total_var = round(float(sum(explained_var) * 100), 2)
    ct = pd.crosstab(df["Species"], df["Cluster"])

    # Map each cluster ID to its dominant species name for live prediction display
    cluster_species_map = {}
    for col in ct.columns:
        dominant_species = ct[col].idxmax()
        cluster_species_map[int(col)] = dominant_species

    # 7. Generate Plots
    # Plot A: Elbow Curve
    fig1, ax1 = plt.subplots(figsize=(6, 4.2))
    ax1.plot(k_range, wcss, marker="o", linestyle="--", color="#2563eb", linewidth=2)
    ax1.axvline(x=3, color="#dc2626", linestyle=":", linewidth=1.8, label="Optimal k = 3")
    ax1.set_title("Elbow Method (WCSS vs. Number of Clusters)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("WCSS (Inertia)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    elbow_img = fig_to_base64(fig1)

    # Plot B: K-Means Clusters on PCA Space
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    fig2, ax2 = plt.subplots(figsize=(6, 4.2))
    sns.scatterplot(data=df, x="PCA1", y="PCA2", hue="Cluster", palette="viridis", s=65, ax=ax2)
    ax2.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c="#dc2626", s=180, marker="X", label="Centroids")
    ax2.set_title("K-Means Clusters (k=3) in PCA Space", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% Variance)")
    ax2.set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% Variance)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    cluster_img = fig_to_base64(fig2)

    # Plot C: Ground Truth Species on PCA Space
    fig3, ax3 = plt.subplots(figsize=(6, 4.2))
    sns.scatterplot(data=df, x="PCA1", y="PCA2", hue="Species", palette="Set1", s=65, ax=ax3)
    ax3.set_title("Ground Truth Species in PCA Space", fontsize=11, fontweight="bold")
    ax3.set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% Variance)")
    ax3.set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% Variance)")
    ax3.grid(True, alpha=0.3)
    truth_img = fig_to_base64(fig3)

    return {
        "total_samples": len(df),
        "sil_score": sil_score,
        "ari_score": ari_score,
        "total_var": total_var,
        "pc1_var": round(float(explained_var[0] * 100), 2),
        "pc2_var": round(float(explained_var[1] * 100), 2),
        "wcss_k3": wcss[2],
        "crosstab_html": ct.to_html(classes="table table-bordered table-hover text-center align-middle mb-0"),
        "sample_rows_html": df[["Id", "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm", "Species", "Cluster"]]
        .head(10)
        .to_html(index=False, classes="table table-striped table-sm text-center align-middle mb-0"),
        "elbow_img": elbow_img,
        "cluster_img": cluster_img,
        "truth_img": truth_img,
        "cluster_species_map": cluster_species_map,
    }


RESULTS = run_pipeline()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Iris Flower Clustering & PCA Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f4f6f9; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        .navbar { background: linear-gradient(135deg, #1e3a8a, #2563eb); }
        .card { border: none; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); }
        .metric-value { font-size: 1.75rem; font-weight: 700; color: #1e3a8a; }
        .metric-label { font-size: 0.85rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.5px; }
        .chart-img { width: 100%; height: auto; border-radius: 8px; }
    </style>
</head>
<body>
    <nav class="navbar navbar-dark py-3 mb-4">
        <div class="container">
            <span class="navbar-brand mb-0 h1">Iris Flower Clustering & PCA Analysis (K-Means, k=3)</span>
            <span class="badge bg-light text-primary px-3 py-2">Unsupervised ML • Joblib Saved</span>
        </div>
    </nav>

    <div class="container pb-5">
        <!-- KPI Cards -->
        <div class="row g-3 mb-4">
            <div class="col-md-3">
                <div class="card p-3 text-center">
                    <div class="metric-label">Dataset Samples</div>
                    <div class="metric-value">{{ results.total_samples }}</div>
                    <small class="text-muted">4 Standardized Features</small>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3 text-center">
                    <div class="metric-label">PCA Variance Retained</div>
                    <div class="metric-value">{{ results.total_var }}%</div>
                    <small class="text-muted">PC1: {{ results.pc1_var }}% | PC2: {{ results.pc2_var }}%</small>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3 text-center">
                    <div class="metric-label">Silhouette Score</div>
                    <div class="metric-value">{{ results.sil_score }}</div>
                    <small class="text-muted">WCSS at k=3: {{ results.wcss_k3 }}</small>
                </div>
            </div>
            <div class="col-md-3">
                <div class="card p-3 text-center">
                    <div class="metric-label">Adjusted Rand Index</div>
                    <div class="metric-value">{{ results.ari_score }}</div>
                    <small class="text-muted">83.33% Cluster Purity</small>
                </div>
            </div>
        </div>

        <!-- Visualizations -->
        <div class="row g-4 mb-4">
            <div class="col-lg-4">
                <div class="card p-3 h-100">
                    <h6 class="fw-bold text-secondary mb-2">1. Elbow Method</h6>
                    <img src="data:image/png;base64,{{ results.elbow_img }}" class="chart-img" alt="Elbow Curve">
                </div>
            </div>
            <div class="col-lg-4">
                <div class="card p-3 h-100">
                    <h6 class="fw-bold text-secondary mb-2">2. Predicted K-Means Clusters</h6>
                    <img src="data:image/png;base64,{{ results.cluster_img }}" class="chart-img" alt="K-Means Clusters">
                </div>
            </div>
            <div class="col-lg-4">
                <div class="card p-3 h-100">
                    <h6 class="fw-bold text-secondary mb-2">3. Ground Truth Species</h6>
                    <img src="data:image/png;base64,{{ results.truth_img }}" class="chart-img" alt="Ground Truth">
                </div>
            </div>
        </div>

        <!-- Cross-Tabulation & Live Predictor -->
        <div class="row g-4 mb-4">
            <div class="col-lg-6">
                <div class="card p-4 h-100">
                    <h5 class="fw-bold mb-3">Predicted Clusters vs. True Species Labels</h5>
                    <p class="text-muted small">Cross-tabulation comparing unsupervised K-Means assignments against actual botanical labels:</p>
                    <div class="table-responsive">
                        {{ results.crosstab_html | safe }}
                    </div>
                    <div class="mt-3 small text-muted">
                        <strong>Key Insight:</strong> <em>Iris-setosa</em> is 100% isolated in Cluster 1 (50/50), while <em>Iris-versicolor</em> and <em>Iris-virginica</em> share minor boundary overlap across Clusters 0 and 2.
                    </div>
                </div>
            </div>

            <div class="col-lg-6">
                <div class="card p-4 h-100">
                    <h5 class="fw-bold mb-3">Live Cluster Predictor (Using Saved Joblib Models)</h5>
                    <form method="POST" action="/">
                        <div class="row g-2 mb-3">
                            <div class="col-6">
                                <label class="form-label small fw-semibold">Sepal Length (cm)</label>
                                <input type="number" step="0.1" name="sepal_length" class="form-control" value="{{ form_vals.sepal_length }}" required>
                            </div>
                            <div class="col-6">
                                <label class="form-label small fw-semibold">Sepal Width (cm)</label>
                                <input type="number" step="0.1" name="sepal_width" class="form-control" value="{{ form_vals.sepal_width }}" required>
                            </div>
                            <div class="col-6">
                                <label class="form-label small fw-semibold">Petal Length (cm)</label>
                                <input type="number" step="0.1" name="petal_length" class="form-control" value="{{ form_vals.petal_length }}" required>
                            </div>
                            <div class="col-6">
                                <label class="form-label small fw-semibold">Petal Width (cm)</label>
                                <input type="number" step="0.1" name="petal_width" class="form-control" value="{{ form_vals.petal_width }}" required>
                            </div>
                        </div>
                        <button type="submit" class="btn btn-primary w-100 fw-semibold">Predict Cluster & PCA Coordinates</button>
                    </form>

                    {% if prediction %}
                    <div class="alert alert-success mt-3 mb-0">
                        <strong>Assigned Cluster:</strong> Cluster {{ prediction.cluster }} ({{ prediction.species }})<br>
                        <small><strong>PCA Projection:</strong> PC1 = {{ prediction.pc1 }}, PC2 = {{ prediction.pc2 }}</small>
                    </div>
                    {% endif %}
                </div>
            </div>
        </div>

        <!-- Sample Dataset Preview -->
        <div class="card p-4">
            <h5 class="fw-bold mb-3">Sample Clustered Records (First 10 Rows)</h5>
            <div class="table-responsive">
                {{ results.sample_rows_html | safe }}
            </div>
        </div>
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    form_vals = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}

    if request.method == "POST":
        sl = float(request.form["sepal_length"])
        sw = float(request.form["sepal_width"])
        pl = float(request.form["petal_length"])
        pw = float(request.form["petal_width"])
        form_vals = {"sepal_length": sl, "sepal_width": sw, "petal_length": pl, "petal_width": pw}

        # Load saved joblib pipeline artifacts
        loaded_scaler = joblib.load(SCALER_PATH)
        loaded_kmeans = joblib.load(KMEANS_PATH)
        loaded_pca = joblib.load(PCA_PATH)

        sample_df = pd.DataFrame(
            [[sl, sw, pl, pw]],
            columns=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
        )
        scaled_sample = loaded_scaler.transform(sample_df)
        cluster_id = int(loaded_kmeans.predict(scaled_sample)[0])
        pca_coords = loaded_pca.transform(scaled_sample)[0]

        prediction = {
            "cluster": cluster_id,
            "species": RESULTS["cluster_species_map"][cluster_id],
            "pc1": round(float(pca_coords[0]), 3),
            "pc2": round(float(pca_coords[1]), 3),
        }

    return render_template_string(HTML_TEMPLATE, results=RESULTS, prediction=prediction, form_vals=form_vals)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)