import streamlit as st

from app_core import OUTPUT_DIR, load_segments

st.title("Clustering analysis")
st.write("Customer segments found without using any outcome (IsCanceled was never used to build or choose the clusters).")

st.subheader("The 3 segments (K-Means, k = 3)")
for info in load_segments().values():
    st.markdown(f"**{info['name']}**  \n{info['text']}")

figures = [
    ("K-Means: choosing k (elbow, silhouette, Davies-Bouldin)", "kmeans_k_search.png"),
    ("K-Means clusters in 2D (PCA)", "kmeans_pca_2d.png"),
    ("Agglomerative: choosing linkage and k", "agglomerative_k_search.png"),
    ("Agglomerative dendrogram (ward)", "agglomerative_dendrogram.png"),
    ("Agglomerative clusters in 2D (PCA)", "agglomerative_pca_2d.png"),
    ("GMM: choosing k and the covariance type (BIC, silhouette, Davies-Bouldin)", "gmm_k_search.png"),
    ("GMM clusters in 2D (PCA)", "gmm_pca_2d.png"),
    ("DBSCAN: k-distance plot (choosing eps)", "dbscan_k_distance.png"),
    ("DBSCAN: clusters and noise for each eps and min_samples", "dbscan_search.png"),
    ("DBSCAN clusters in 2D (PCA, noise in grey)", "dbscan_pca_2d.png"),
]
for title, name in figures:
    path = OUTPUT_DIR / "clustering" / name
    if path.exists():
        st.subheader(title)
        st.image(str(path))
