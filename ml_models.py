"""
ml_models.py
------------
All unsupervised-learning logic:
  - K-Means clustering  (Task 2)
  - Density / KDE anomaly detection  (Task 3)
  - PCA dimensionality reduction  (Task 4)
  - Collaborative-filtering recommendation system  (Task 5)
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import gaussian_kde
from scipy.spatial.distance import cosine


# ════════════════════════════════════════════════════════════
#  TASK 2 – K-MEANS CLUSTERING
# ════════════════════════════════════════════════════════════

def compute_elbow(X_scaled: np.ndarray,
                  k_range: range = range(2, 11)) -> dict:
    """Return inertia and silhouette scores for each k."""
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    return {"k": list(k_range),
            "inertia": inertias,
            "silhouette": silhouettes}


def fit_kmeans(X_scaled: np.ndarray, k: int = 4) -> tuple:
    """Fit K-Means and return (model, labels)."""
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    return km, labels, sil


def cluster_summary(df_clean: pd.DataFrame,
                    labels: np.ndarray,
                    feature_cols: list) -> pd.DataFrame:
    """Per-cluster mean statistics."""
    df = df_clean[feature_cols].copy()
    df["Cluster"] = labels
    return df.groupby("Cluster").mean().round(2)


# ════════════════════════════════════════════════════════════
#  TASK 3 – DENSITY ESTIMATION & ANOMALY DETECTION
# ════════════════════════════════════════════════════════════

def detect_anomalies_kde(df_clean: pd.DataFrame,
                         feature_cols: list,
                         threshold_percentile: float = 2.0) -> tuple:
    """
    Use Gaussian KDE on the two most informative spend-related features.
    Points whose density falls below the given percentile are anomalies.
    Returns (anomaly_flags, log_densities, threshold).
    """
    X = df_clean[["monthly_spend", "monthly_visits"]].values.T
    kde = gaussian_kde(X, bw_method="scott")
    log_density = np.log(kde(X) + 1e-10)

    threshold = np.percentile(log_density, threshold_percentile)
    anomaly_flags = log_density < threshold
    return anomaly_flags, log_density, threshold


def detect_anomalies_mahal(df_scaled: pd.DataFrame,
                           threshold_percentile: float = 97.0) -> tuple:
    """
    Mahalanobis-distance-based anomaly detection on all features.
    Returns (anomaly_flags, distances, threshold).
    """
    X = df_scaled.values
    mu   = X.mean(axis=0)
    cov  = np.cov(X, rowvar=False)
    try:
        cov_inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov)

    diff = X - mu
    dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, cov_inv, diff))
    threshold = np.percentile(dist, threshold_percentile)
    anomaly_flags = dist > threshold
    return anomaly_flags, dist, threshold


# ════════════════════════════════════════════════════════════
#  TASK 4 – PCA
# ════════════════════════════════════════════════════════════

def apply_pca(X_scaled: np.ndarray,
              n_components: int = None) -> tuple:
    """
    Fit PCA and return:
      pca            : fitted PCA object
      X_pca          : transformed array
      explained_var  : per-component explained variance ratio
      cumulative_var : cumulative explained variance
    """
    if n_components is None:
        n_components = X_scaled.shape[1]
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    ev  = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    return pca, X_pca, ev, cum


def components_df(pca: PCA, feature_cols: list) -> pd.DataFrame:
    """Return loadings as a labelled DataFrame."""
    return pd.DataFrame(
        pca.components_,
        columns=feature_cols,
        index=[f"PC{i+1}" for i in range(pca.n_components_)],
    ).round(3)


# ════════════════════════════════════════════════════════════
#  TASK 5 – COLLABORATIVE FILTERING RECOMMENDATION SYSTEM
# ════════════════════════════════════════════════════════════

def build_user_item_matrix(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot ratings into a user × product matrix (NaN = unrated)."""
    return ratings_df.pivot_table(
        index="customer_id", columns="product_id",
        values="rating", aggfunc="mean",
    )


def _cosine_sim_users(matrix: pd.DataFrame) -> pd.DataFrame:
    """User-user cosine similarity on mean-imputed matrix."""
    filled = matrix.fillna(matrix.mean())
    arr    = filled.values
    # Normalise rows
    norms  = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normed = arr / norms
    sim    = normed @ normed.T
    return pd.DataFrame(sim,
                        index=matrix.index,
                        columns=matrix.index)


def recommend_for_user(user_id: str,
                       matrix: pd.DataFrame,
                       sim_df: pd.DataFrame,
                       top_n_users: int = 10,
                       top_n_items: int = 5) -> pd.DataFrame:
    """
    User-based collaborative filtering.
    Returns a DataFrame with columns [product_id, predicted_rating].
    """
    if user_id not in matrix.index:
        return pd.DataFrame(columns=["product_id", "predicted_rating"])

    # Products the target user has NOT rated
    user_rated   = matrix.loc[user_id].dropna().index.tolist()
    unrated_prods = [p for p in matrix.columns if p not in user_rated]
    if not unrated_prods:
        return pd.DataFrame(columns=["product_id", "predicted_rating"])

    # Top-N similar users (excluding self)
    sim_scores = sim_df[user_id].drop(user_id).nlargest(top_n_users)
    neighbour_ids = sim_scores.index.tolist()

    scores = {}
    for prod in unrated_prods:
        col = matrix[prod]
        # Only neighbours who rated this product
        rated_neigh = col[neighbour_ids].dropna()
        if rated_neigh.empty:
            continue
        sims = sim_scores[rated_neigh.index]
        if sims.sum() == 0:
            continue
        scores[prod] = float(np.dot(rated_neigh, sims) / sims.sum())

    if not scores:
        return pd.DataFrame(columns=["product_id", "predicted_rating"])

    recs = (pd.Series(scores, name="predicted_rating")
              .sort_values(ascending=False)
              .head(top_n_items)
              .reset_index()
              .rename(columns={"index": "product_id"}))
    recs["predicted_rating"] = recs["predicted_rating"].round(2)
    return recs


def batch_recommend(matrix: pd.DataFrame,
                    sim_df: pd.DataFrame,
                    user_ids: list,
                    top_n_items: int = 5) -> dict:
    """Return recommendations for multiple users."""
    return {uid: recommend_for_user(uid, matrix, sim_df,
                                    top_n_items=top_n_items)
            for uid in user_ids}
