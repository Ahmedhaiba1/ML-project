import time 
import numpy as np
import pandas as pd 
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.mixture import GaussianMixture 
from cluster_data import OUTPUT_DIR , RANDOM_STATE , prepare_features
from cluster_baseline import evaluate_labels , sample_indices

TUNING_K_VALUES = [2,3,4,5,6,7,8]
SILHOUETTE_SAMPLE = 10000
AGGLOMERATIVE_SAMPLE = 10000
def tune_kmeans(X):
    results =[]
    for k in TUNING_K_VALUES:
        start_time = time.time()
        model = KMeans(
            n_clusters=k,
            random_state = RANDOM_STATE,
            n_init = 10,
        )
        labels = model.fit_predict(X)
        end_time = time.time()
        execution_time = end_time - start_time
        metrics = evaluate_labels(X , labels)
        metrics["algorithm"] = "KMeans"
        metrics["k"] = k
        metrics["execution_time"] = execution_time
        results.append(metrics)
    return results


def tune_agglomerative(X):
    results = []

    idx = sample_indices(len(X), AGGLOMERATIVE_SAMPLE)
    X_sample = X[idx]

    for k in TUNING_K_VALUES:
        for linkage in ["ward", "complete", "average"]:

            start_time = time.time()

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage,
            )

            labels = model.fit_predict(X_sample)

            execution_time = time.time() - start_time

            metrics = evaluate_labels(X_sample, labels)

            metrics["algorithm"] = "Agglomerative"
            metrics["k"] = k
            metrics["linkage"] = linkage
            metrics["execution_time"] = round(execution_time, 2)

            results.append(metrics)

    return results


def tune_gmm(X):
    results = []

    covariance_types = ["full", "tied", "diag", "spherical"]

    for k in TUNING_K_VALUES:
        for covariance in covariance_types:

            start_time = time.time()

            model = GaussianMixture(
                n_components=k,
                covariance_type=covariance,
                random_state=RANDOM_STATE,
                n_init=3,
                reg_covar=1e-6
            )

            labels = model.fit_predict(X)

            execution_time = time.time() - start_time

            metrics = evaluate_labels(X, labels)

            metrics["algorithm"] = "GMM"
            metrics["k"] = k
            metrics["covariance_type"] = covariance
            metrics["execution_time"] = round(execution_time, 2)
            metrics["BIC"] = round(model.bic(X), 2)
            metrics["AIC"] = round(model.aic(X), 2)

            results.append(metrics)

    return results


def run_tuning():

    _, X, _, _ = prepare_features()

    kmeans_results = tune_kmeans(X)

    agglomerative_results = tune_agglomerative(X)

    gmm_results = tune_gmm(X)

    all_results = (
        kmeans_results
        + agglomerative_results
        + gmm_results
    )

    results_df = pd.DataFrame(all_results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        OUTPUT_DIR / "tuning_results.csv",
        index=False
    )

    return results_df


