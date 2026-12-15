"""DBSCAN clustering using the shared K-Means preprocessing pipeline."""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score

from cluster_baseline import sample_indices
from cluster_data import OUTPUT_DIR, RANDOM_STATE, prepare_features

DBSCAN_SAMPLE = 10_000
EPS = 2.0
MIN_SAMPLES = 10
SILHOUETTE_SAMPLE = 2_000


def evaluate_dbscan(X: np.ndarray, labels: np.ndarray) -> dict:
    """Score DBSCAN clusters without treating noise points as a cluster."""
    non_noise = labels != -1
    cluster_labels = labels[non_noise]
    clusters = np.unique(cluster_labels)
    sizes = pd.Series(labels).value_counts().sort_index().to_dict()

    silhouette = np.nan
    davies_bouldin = np.nan
    if len(clusters) >= 2 and len(cluster_labels) > len(clusters):
        X_clustered = X[non_noise]
        silhouette = silhouette_score(
            X_clustered,
            cluster_labels,
            sample_size=min(SILHOUETTE_SAMPLE, len(cluster_labels)),
            random_state=RANDOM_STATE,
        )
        davies_bouldin = davies_bouldin_score(X_clustered, cluster_labels)

    smallest_cluster_pct = np.nan
    if len(cluster_labels):
        cluster_sizes = pd.Series(cluster_labels).value_counts()
        smallest_cluster_pct = 100 * cluster_sizes.min() / len(cluster_labels)

    return {
        "n_clusters": len(clusters),
        "noise_pct": round(float(100 * np.mean(~non_noise)), 2),
        "silhouette": round(float(silhouette), 4) if not np.isnan(silhouette) else np.nan,
        "davies_bouldin": (
            round(float(davies_bouldin), 4) if not np.isnan(davies_bouldin) else np.nan
        ),
        "smallest_cluster_pct": (
            round(float(smallest_cluster_pct), 2)
            if not np.isnan(smallest_cluster_pct)
            else np.nan
        ),
        "cluster_sizes": sizes,
    }


def run_dbscan() -> pd.DataFrame:
    """Fit DBSCAN on a fixed sample of the shared preprocessed feature matrix."""
    df_clean, X, _, _ = prepare_features()
    idx = sample_indices(len(X), DBSCAN_SAMPLE)
    X_sample = X[idx]

    start = time.time()
    model = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES, n_jobs=-1)
    labels = model.fit_predict(X_sample)
    result = evaluate_dbscan(X_sample, labels)
    result.update(
        algorithm="DBSCAN",
        settings=f"eps={EPS}, min_samples={MIN_SAMPLES}",
        rows_used=len(X_sample),
        train_time_s=round(time.time() - start, 2),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    assignments = df_clean.iloc[idx].copy()
    assignments["Cluster"] = labels
    assignments.to_csv(OUTPUT_DIR / "dbscan_cluster_assignments.csv", index=False)

    columns = [
        "algorithm",
        "settings",
        "rows_used",
        "n_clusters",
        "noise_pct",
        "silhouette",
        "davies_bouldin",
        "smallest_cluster_pct",
        "train_time_s",
        "cluster_sizes",
    ]
    results = pd.DataFrame([result])[columns]
    results.to_csv(OUTPUT_DIR / "dbscan_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_dbscan()
    print("\nDBSCAN RESULTS")
    print("=" * 60)
    print(results.drop(columns=["cluster_sizes"]).to_string(index=False))
    print(f"\nCluster sizes: {results.iloc[0]['cluster_sizes']}")
    print(f"Saved results to: {OUTPUT_DIR}")
