"""Clustering: baseline vs optimized K-Means, Agglomerative, GMM and DBSCAN on the same features and rules.

Run from the project folder:  python main.py cluster --algorithm kmeans   (or agglomerative, gmm, dbscan, all)
The steps are the same as in the clustering notebooks. Settings are chosen with unsupervised scores only:
the size rule (no cluster under 1% or over 90%), then the lowest Davies-Bouldin.
"""
import time

import joblib
import matplotlib

matplotlib.use("Agg")                    # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from Src.clustering.common import (ARTIFACT_DIR, OUTPUT_DIR, RANDOM_STATE, add_has_kids, build_preprocessor,
                                   describe_clusters, passes_size_rule, sample_rows, score_clusters)
from Src.data.cleaning import load_clean


def prepare():
    """Cleaned bookings + HasKids, the fitted preprocessor and the number matrix X."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_has_kids(load_clean())
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(df)
    print("X shape (bookings, columns):", X.shape)
    return df, preprocessor, X


def timed_fit(model, X):
    start = time.time()
    labels = model.fit_predict(X)
    return labels, round(time.time() - start, 2)


def pca_plot(X, labels, title, file_name):
    """2D picture of the clusters: PCA squashes all columns into 2, only to draw them (noise = -1 in grey)."""
    X_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    plt.figure(figsize=(8, 6))
    for c in sorted(set(labels)):
        points = X_2d[labels == c]
        if c == -1:
            plt.scatter(points[:, 0], points[:, 1], s=4, alpha=0.3, color="lightgrey", label="noise")
        else:
            plt.scatter(points[:, 0], points[:, 1], s=4, alpha=0.35, label=f"cluster {c}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend(markerscale=3)
    plt.savefig(OUTPUT_DIR / file_name, dpi=120)
    plt.close()


def save_tables(prefix, search, comparison, data):
    profile, segments = describe_clusters(data)
    search.to_csv(OUTPUT_DIR / f"{prefix}_tuning_results.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / f"{prefix}_baseline_vs_tuned.csv", index=False)
    profile.to_csv(OUTPUT_DIR / f"{prefix}_cluster_profiles.csv")
    segments.to_csv(OUTPUT_DIR / f"{prefix}_market_segments.csv")
    print(comparison.to_string(index=False))
    print(profile.to_string())


def kmeans():
    """K-Means on all bookings: baseline k = 8 (default), then k = 2 to 10."""
    df, preprocessor, X = prepare()
    baseline = score_clusters(X, KMeans(random_state=RANDOM_STATE).fit_predict(X))

    rows = []
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels, seconds = timed_fit(model, X)
        rows.append({"k": k, "inertia": round(model.inertia_), "fit_time_s": seconds, **score_clusters(X, labels)})
    search = pd.DataFrame(rows)
    best = search[passes_size_rule(search)].sort_values("davies_bouldin").iloc[0]
    best_k = int(best["k"])

    final_model = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    df["cluster"] = final_model.fit_predict(X)
    comparison = pd.DataFrame([
        {"model": "K-Means baseline", "settings": "k=8 (default)", **baseline},
        {"model": "K-Means tuned", "settings": f"k={best_k}, n_init=10", **score_clusters(X, df["cluster"])},
    ])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(axes, ["inertia", "silhouette", "davies_bouldin"],
                              ["Elbow (inertia) - look for the bend", "Silhouette - higher is better",
                               "Davies-Bouldin - lower is better"]):
        ax.plot(search["k"], search[col], marker="o")
        ax.set_title(title)
        ax.set_xlabel("k (number of clusters)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "kmeans_k_search.png", dpi=120)
    plt.close()
    pca_plot(X, df["cluster"].values, f"K-Means clusters (k={best_k}) in 2D using PCA", "kmeans_pca_2d.png")

    save_tables("kmeans", search, comparison, df)
    # the app uses these two files to put a NEW booking into a segment
    joblib.dump(preprocessor, ARTIFACT_DIR / "kmeans_preprocessor.joblib")
    joblib.dump(final_model, ARTIFACT_DIR / "kmeans_model.joblib")
    return comparison


def agglomerative():
    """Agglomerative on the fixed 10,000 sample: baseline k = 2 ward (default), then 3 linkages x k = 2 to 10."""
    df, _, X = prepare()
    idx = sample_rows(len(X))
    X_s, df_s = X[idx], df.iloc[idx].reset_index(drop=True)
    baseline = score_clusters(X_s, AgglomerativeClustering().fit_predict(X_s))

    rows = []
    for linkage_type in ["ward", "average", "complete"]:
        for k in range(2, 11):
            labels, seconds = timed_fit(AgglomerativeClustering(n_clusters=k, linkage=linkage_type), X_s)
            rows.append({"linkage": linkage_type, "k": k, "fit_time_s": seconds, **score_clusters(X_s, labels)})
    search = pd.DataFrame(rows)
    best = search[passes_size_rule(search)].sort_values("davies_bouldin").iloc[0]
    best_k, best_linkage = int(best["k"]), best["linkage"]

    df_s["cluster"] = AgglomerativeClustering(n_clusters=best_k, linkage=best_linkage).fit_predict(X_s)
    comparison = pd.DataFrame([
        {"model": "Agglomerative baseline", "settings": "k=2, ward (default)", **baseline},
        {"model": "Agglomerative tuned", "settings": f"k={best_k}, {best_linkage}", **score_clusters(X_s, df_s["cluster"])},
    ])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for linkage_type, part in search.groupby("linkage", sort=False):
        axes[0].plot(part["k"], part["silhouette"], marker="o", label=linkage_type)
        axes[1].plot(part["k"], part["davies_bouldin"], marker="o", label=linkage_type)
    axes[0].set_title("Silhouette - higher is better")
    axes[1].set_title("Davies-Bouldin - lower is better")
    for ax in axes:
        ax.set_xlabel("k (number of clusters)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "agglomerative_k_search.png", dpi=120)
    plt.close()

    # dendrogram on 2,000 of the sampled bookings so it stays readable
    small = np.random.RandomState(RANDOM_STATE).choice(len(X_s), size=2_000, replace=False)
    tree = linkage(X_s[small], method=best_linkage)
    cut = (tree[-best_k, 2] + tree[-best_k + 1, 2]) / 2
    plt.figure(figsize=(12, 5))
    dendrogram(tree, truncate_mode="lastp", p=30)
    plt.axhline(y=cut, color="red", linestyle="--", label=f"cut -> {best_k} clusters")
    plt.title(f"Dendrogram ({best_linkage} linkage, 2,000-booking sample)")
    plt.ylabel("merge distance")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "agglomerative_dendrogram.png", dpi=120)
    plt.close()
    pca_plot(X_s, df_s["cluster"].values, f"Agglomerative clusters (k={best_k}, {best_linkage}) in 2D using PCA",
             "agglomerative_pca_2d.png")

    save_tables("agglomerative", search, comparison, df_s)
    return comparison


def gmm():
    """GMM on all bookings: baseline k = 8, then k x covariance type x reg_covar; stability across seeds."""
    df, preprocessor, X = prepare()
    baseline = score_clusters(X, GaussianMixture(n_components=8, random_state=RANDOM_STATE).fit_predict(X))

    rows = []
    for k in range(2, 11):
        for cov in ["full", "tied", "diag", "spherical"]:
            if cov == "full" and k > 6:            # full is slow, only up to k = 6
                continue
            for reg in [1e-4, 1e-2]:
                model = GaussianMixture(n_components=k, covariance_type=cov, reg_covar=reg, random_state=RANDOM_STATE)
                labels, seconds = timed_fit(model, X)
                rows.append({"k": k, "covariance_type": cov, "reg_covar": reg, "fit_time_s": seconds,
                             "converged": model.converged_, "bic": round(model.bic(X)), **score_clusters(X, labels)})
    search = pd.DataFrame(rows)
    valid = search[search["converged"] & passes_size_rule(search)]
    best = valid.sort_values("davies_bouldin").iloc[0]
    settings = {"n_components": int(best["k"]), "covariance_type": best["covariance_type"],
                "reg_covar": float(best["reg_covar"])}

    final_model = GaussianMixture(n_init=10, random_state=RANDOM_STATE, **settings)
    df["cluster"] = final_model.fit_predict(X)
    comparison = pd.DataFrame([
        {"model": "GMM baseline", "settings": "k=8, full (default)", **baseline},
        {"model": "GMM tuned", "settings": f"k={settings['n_components']}, {settings['covariance_type']}, "
                                           f"reg_covar={settings['reg_covar']:g}, n_init=10",
         **score_clusters(X, df["cluster"])},
    ])
    for seed in [1, 2, 3]:
        other = GaussianMixture(n_init=10, random_state=seed, **settings).fit_predict(X)
        print(f"Stability, seed {seed}: ARI =", round(adjusted_rand_score(df["cluster"], other), 3))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for (cov, reg), part in search.groupby(["covariance_type", "reg_covar"]):
        for ax, col in zip(axes, ["bic", "silhouette", "davies_bouldin"]):
            ax.plot(part["k"], part[col], "-" if reg == 1e-2 else "--", marker="o", label=f"{cov}, reg={reg:g}")
    for ax, title in zip(axes, ["BIC - lower is better", "Silhouette - higher is better",
                                "Davies-Bouldin - lower is better"]):
        ax.set_title(title)
        ax.set_xlabel("k (number of clusters)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gmm_k_search.png", dpi=120)
    plt.close()
    pca_plot(X, df["cluster"].values, f"GMM clusters (k={settings['n_components']}, {settings['covariance_type']}) "
             "in 2D using PCA", "gmm_pca_2d.png")

    save_tables("gmm", search, comparison, df)
    joblib.dump(preprocessor, ARTIFACT_DIR / "gmm_preprocessor.joblib")
    joblib.dump(final_model, ARTIFACT_DIR / "gmm_model.joblib")
    return comparison


def score_dbscan(X, labels):
    """Shared scores on the clustered bookings only (label -1 = noise), plus % noise and scores with noise."""
    clustered = labels != -1
    row = {"n_clusters": len(set(labels[clustered])), "noise_%": round(float(100 * (~clustered).mean()), 2)}
    if row["n_clusters"] >= 2:
        row.update(score_clusters(X[clustered], labels[clustered]))
        row["silhouette_with_noise"] = round(float(silhouette_score(X, labels)), 4)
        row["davies_bouldin_with_noise"] = round(float(davies_bouldin_score(X, labels)), 4)
    return row


def dbscan():
    """DBSCAN on the same 10,000 sample: baseline eps 0.5 / min_samples 5 (default), then eps x min_samples."""
    df, _, X = prepare()
    idx = sample_rows(len(X))
    X_s, df_s = X[idx], df.iloc[idx].reset_index(drop=True)

    plt.figure(figsize=(8, 5))
    for min_samples in [10, 20, 40, 80]:
        distances = NearestNeighbors(n_neighbors=min_samples).fit(X_s).kneighbors(X_s)[0][:, -1]
        plt.plot(np.sort(distances), label=f"min_samples = {min_samples}")
    plt.xlabel("bookings, sorted by distance")
    plt.ylabel("distance to the k-th neighbour")
    plt.title("k-distance plot (helps to pick the eps values to try)")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "dbscan_k_distance.png", dpi=120)
    plt.close()

    baseline = score_dbscan(X_s, DBSCAN().fit_predict(X_s))
    rows = []
    for min_samples in [10, 20, 40, 80]:
        for eps in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
            labels, seconds = timed_fit(DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1), X_s)
            rows.append({"min_samples": min_samples, "eps": eps, "fit_time_s": seconds, **score_dbscan(X_s, labels)})
    search = pd.DataFrame(rows)
    # DBSCAN only: at most 20% noise, because a noise booking gets no segment at all
    valid = search[passes_size_rule(search) & (search["noise_%"] <= 20)]
    best = valid.sort_values("davies_bouldin").iloc[0]
    eps, min_samples = float(best["eps"]), int(best["min_samples"])

    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X_s)
    df_s["cluster"] = labels
    comparison = pd.DataFrame([
        {"model": "DBSCAN baseline", "settings": "eps=0.5, min_samples=5 (default)", **baseline},
        {"model": "DBSCAN tuned", "settings": f"eps={eps}, min_samples={min_samples}", **score_dbscan(X_s, labels)},
    ])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ms, part in search.groupby("min_samples"):
        axes[0].plot(part["eps"], part["n_clusters"], marker="o", label=f"min_samples = {ms}")
        axes[1].plot(part["eps"], part["noise_%"], marker="o", label=f"min_samples = {ms}")
    axes[0].set_title("Number of clusters")
    axes[0].set_yscale("log")
    axes[1].set_title("% of bookings marked as noise")
    for ax in axes:
        ax.set_xlabel("eps")
        ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "dbscan_search.png", dpi=120)
    plt.close()
    pca_plot(X_s, labels, f"DBSCAN clusters (eps={eps}, min_samples={min_samples}) in 2D using PCA",
             "dbscan_pca_2d.png")

    save_tables("dbscan", search, comparison, df_s)
    return comparison


ALGORITHMS = {"kmeans": kmeans, "agglomerative": agglomerative, "gmm": gmm, "dbscan": dbscan}
