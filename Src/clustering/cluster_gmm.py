"""
Clustering - Gaussian Mixture Model: baseline vs tuned.

Same protocol as K-Means (notebooks/clustering_tuning.ipynb):
  * same preprocessed matrix  : cluster_data.prepare_features() (log+scale numerics,
                                one-hot categoricals, no outcome columns)
  * same scores               : silhouette (10,000-row sample), Davies-Bouldin,
                                smallest / largest cluster %
  * same baseline idea        : library defaults, k = 8 (K-Means baseline is k=8 too)
  * same outputs              : search table, baseline-vs-tuned table, cluster profiles,
                                PCA 2D figure, saved model + preprocessor

No label is used to build or choose a model. IsCanceled appears only in the
profile table, AFTER clustering, to describe the groups.

Search space : n_components 2-10 x covariance_type {full, tied, diag, spherical}
               x reg_covar {1e-4, 1e-2}   (full capped at K<=6 for runtime)
Selection    : lowest rank-sum of (silhouette desc, Davies-Bouldin asc) among fits that
               converged and have smallest cluster >= MIN_CLUSTER_PCT; BIC breaks ties.
"""
import itertools
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from cluster_data import ARTIFACT_DIR, OUTPUT_DIR, RANDOM_STATE, prepare_features

K_RANGE = range(2, 11)
COV_TYPES = ["full", "tied", "diag", "spherical"]
REG_COVARS = [1e-4, 1e-2]
FULL_MAX_K = 6
N_INIT = 1        # during the grid search (speed)
FINAL_N_INIT = 10  # final model + stability checks: more restarts -> stable local optimum
MIN_CLUSTER_PCT = 2.0
BASELINE_K = 8  # same as the K-Means baseline (library default k=8)


def score_clusters(X, labels):
    """Identical scoring to the K-Means notebook."""
    sizes = pd.Series(labels).value_counts()
    return {
        "silhouette": round(silhouette_score(X, labels, sample_size=10_000,
                                             random_state=RANDOM_STATE), 4),
        "davies_bouldin": round(davies_bouldin_score(X, labels), 4),
        "smallest_cluster_%": round(100 * sizes.min() / len(labels), 2),
        "largest_cluster_%": round(100 * sizes.max() / len(labels), 2),
    }


def fit_score(X, **params):
    start = time.time()
    model = GaussianMixture(random_state=RANDOM_STATE, **params).fit(X)
    labels = model.predict(X)
    row = score_clusters(X, labels)
    row.update(converged=bool(model.converged_), n_iter=int(model.n_iter_),
               bic=round(float(model.bic(X))), train_time_s=round(time.time() - start, 2))
    return model, labels, row


def search(X):
    rows = []
    for k, cov, reg in itertools.product(K_RANGE, COV_TYPES, REG_COVARS):
        if cov == "full" and k > FULL_MAX_K:
            continue
        _, _, r = fit_score(X, n_components=k, covariance_type=cov, reg_covar=reg, n_init=N_INIT)
        rows.append({"k": k, "covariance_type": cov, "reg_covar": reg, **r})
        print(f"K={k:<2} {cov:<9} reg={reg:<7g} sil={r['silhouette']} "
              f"db={r['davies_bouldin']} conv={r['converged']}", flush=True)
    return pd.DataFrame(rows)


def pick_best(grid):
    ok = grid[grid["converged"] & (grid["smallest_cluster_%"] >= MIN_CLUSTER_PCT)].copy()
    if ok.empty:
        raise RuntimeError("No configuration passed the convergence / min-size guard rail.")
    ok["rank_sum"] = ok["silhouette"].rank(ascending=False) + ok["davies_bouldin"].rank()
    return ok.sort_values(["rank_sum", "bic"]).iloc[0]


def make_profile(df):
    df = df.copy()
    df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    p = df.groupby("cluster").agg(
        bookings=("LeadTime", "size"), avg_lead_time=("LeadTime", "mean"),
        avg_nights=("TotalNights", "mean"), avg_adr=("ADR", "mean"),
        avg_adults=("Adults", "mean"), share_with_kids=("HasKids", "mean"),
        avg_confidence=("confidence", "mean")).round(2)
    for col in ["MarketSegment", "CustomerType", "DistributionChannel", "Meal"]:
        p["top_" + col] = df.groupby("cluster")[col].agg(lambda v: v.mode()[0])
    # AFTER clustering only, to describe groups. Never used to build or choose them.
    p["cancel_rate"] = df.groupby("cluster")["IsCanceled"].mean().round(3)
    return p


def run_gmm():
    df, X, _, preprocessor = prepare_features()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # baseline: library defaults (full covariance, reg_covar=1e-6, n_init=1), k=8
    _, _, base = fit_score(X, n_components=BASELINE_K)

    grid = search(X)
    best = pick_best(grid)
    params = dict(n_components=int(best["k"]), covariance_type=best["covariance_type"],
                  reg_covar=float(best["reg_covar"]), n_init=FINAL_N_INIT)
    model, labels, tuned = fit_score(X, **params)
    proba = model.predict_proba(X)

    keep = ["silhouette", "davies_bouldin", "smallest_cluster_%", "largest_cluster_%"]
    comparison = pd.DataFrame([
        {"model": "GMM baseline",
         "settings": f"k={BASELINE_K} (default), covariance=full, reg_covar=1e-6",
         **{c: base[c] for c in keep}},
        {"model": "GMM tuned",
         "settings": f"k={params['n_components']}, covariance={params['covariance_type']}, "
                     f"reg_covar={params['reg_covar']:g}, n_init={FINAL_N_INIT}",
         **{c: tuned[c] for c in keep}},
    ])

    # stability: same config, different seeds / 80% subsamples (labels never used)
    ari_seed = [adjusted_rand_score(labels, GaussianMixture(
        random_state=100 + s, **params).fit(X).predict(X)) for s in range(1, 4)]
    ari_sub = []
    for s in range(1, 4):
        idx = np.random.RandomState(200 + s).choice(len(X), int(0.8 * len(X)), replace=False)
        ari_sub.append(adjusted_rand_score(labels, GaussianMixture(
            random_state=RANDOM_STATE, **params).fit(X[idx]).predict(X)))

    df["cluster"] = labels
    df["confidence"] = proba.max(axis=1)
    profile = make_profile(df)

    # figures
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X2 = pca.fit_transform(X)
    plt.figure(figsize=(8, 6))
    for c in range(params["n_components"]):
        pts = X2[labels == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.3, label=f"cluster {c}")
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.title(f"GMM (k={params['n_components']}, {params['covariance_type']}) in 2D PCA "
              f"({pca.explained_variance_ratio_.sum() * 100:.1f}% variance kept)")
    plt.legend(markerscale=3)
    plt.savefig(OUTPUT_DIR / "gmm_pca_2d.png", dpi=120); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for cov in COV_TYPES:
        for reg, ls in zip(REG_COVARS, ["--", "-"]):
            s = grid[(grid.covariance_type == cov) & (grid.reg_covar == reg)]
            for a, col in zip(ax, ["bic", "silhouette", "davies_bouldin"]):
                a.plot(s["k"], s[col], ls, marker="o", label=f"{cov}, reg={reg:g}")
    for a, t in zip(ax, ["BIC (lower better)", "Silhouette (higher better)",
                         "Davies-Bouldin (lower better)"]):
        a.set_title(t); a.set_xlabel("k (components)"); a.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "gmm_k_search.png", dpi=120); plt.close()

    # saved results + artifacts
    grid.to_csv(OUTPUT_DIR / "gmm_tuning_results.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "gmm_baseline_vs_tuned.csv", index=False)
    profile.to_csv(OUTPUT_DIR / "gmm_cluster_profiles.csv")
    joblib.dump(preprocessor, ARTIFACT_DIR / "gmm_preprocessor.joblib")
    joblib.dump(model, ARTIFACT_DIR / "gmm_model.joblib")

    return grid, comparison, profile, params, ari_seed, ari_sub, model


if __name__ == "__main__":
    grid, comparison, profile, params, ari_seed, ari_sub, model = run_gmm()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nGMM BASELINE vs TUNED\n" + "=" * 60)
    print(comparison.to_string(index=False))
    print(f"\nBest config: {params} | converged={model.converged_}")
    print(f"Stability ARI, reseeds: {np.round(ari_seed, 3)} | 80% subsamples: {np.round(ari_sub, 3)}")
    print("\nCLUSTER PROFILES\n" + "=" * 60)
    print(profile.to_string())
    print(f"\nSaved to {OUTPUT_DIR} and {ARTIFACT_DIR}")
