"""Shared clustering pieces: the same features, scores, size rule and profile table for every algorithm."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from Src.data.cleaning import PROJECT_DIR, RANDOM_STATE

OUTPUT_DIR = PROJECT_DIR / "outputs" / "clustering"
ARTIFACT_DIR = PROJECT_DIR / "artifacts" / "clustering"
SAMPLE_SIZE = 10_000                    # Agglomerative and DBSCAN: fixed random sample (all pairs / neighbours)

# Only information known when the booking is made.
# NOT used: IsCanceled, ReservationStatus, ReservationStatusDate (the final outcome = leakage)
# NOT used: DepositType (the clusters were almost the same without it and the scores slightly better)
LOG_FEATURES = ["LeadTime", "TotalNights", "ADR"]      # long right tail -> log first, then scale
SCALE_FEATURES = ["Adults"]
BINARY_FEATURES = ["HasKids"]                          # Children + Babies > 0
CATEGORICAL_FEATURES = ["MarketSegment", "DistributionChannel", "CustomerType",
                        "Meal", "ReservedRoomType", "ArrivalDateMonth"]


def add_has_kids(df):
    """One yes/no column instead of two rare counts."""
    df = df.copy()
    df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    return df


def build_preprocessor():
    """log + scale the skewed numbers, scale Adults, keep HasKids, one-hot the categories (under 1% grouped)."""
    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])
    one_hot = OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist", sparse_output=False)
    return ColumnTransformer([
        ("log_scale", log_then_scale, LOG_FEATURES),
        ("scale", StandardScaler(), SCALE_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
        ("onehot", one_hot, CATEGORICAL_FEATURES),
    ])


def sample_rows(n_rows):
    """The same fixed 10,000-booking sample as in the Agglomerative and DBSCAN notebooks."""
    return np.random.RandomState(RANDOM_STATE).choice(n_rows, size=SAMPLE_SIZE, replace=False)


def score_clusters(X, labels):
    """Silhouette (higher = better), Davies-Bouldin (lower = better) and the cluster sizes in %."""
    sizes = pd.Series(labels).value_counts(normalize=True) * 100
    return {
        # silhouette compares every pair of bookings, so it is measured on a fixed 10,000-booking sample
        "silhouette": round(float(silhouette_score(X, labels, sample_size=10_000, random_state=RANDOM_STATE)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
        "smallest_cluster_%": round(float(sizes.min()), 2),
        "largest_cluster_%": round(float(sizes.max()), 2),
    }


def passes_size_rule(table):
    """No tiny cluster (under 1%) and no giant cluster (over 90% = one big group plus outliers)."""
    return (table["smallest_cluster_%"] >= 1) & (table["largest_cluster_%"] <= 90)


def describe_clusters(data):
    """Average booking, most common categories and cancel rate of each cluster.
    IsCanceled is only used here to DESCRIBE the clusters, never to build or choose them."""
    profile = data.groupby("cluster").agg(
        bookings=("LeadTime", "size"),
        avg_lead_time=("LeadTime", "mean"),
        avg_nights=("TotalNights", "mean"),
        avg_adr=("ADR", "mean"),
        avg_adults=("Adults", "mean"),
        share_with_kids=("HasKids", "mean"),
    ).round(2)
    profile["bookings_%"] = (100 * profile["bookings"] / len(data)).round(1)
    for col in ["MarketSegment", "CustomerType", "DistributionChannel", "Meal"]:
        profile["top_" + col] = data.groupby("cluster")[col].agg(lambda values: values.mode()[0])
    profile["cancel_rate"] = data.groupby("cluster")["IsCanceled"].mean().round(3)

    # % of each market segment inside each cluster (each column adds up to 100)
    segments = (pd.crosstab(data["MarketSegment"], data["cluster"], normalize="columns") * 100).round(1)
    return profile, segments
