"""
visualizations.py
-----------------
Plotly-based chart helpers for every task.
All functions return a plotly Figure object.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── shared colour palette ──────────────────────────────────
PALETTE   = px.colors.qualitative.Bold
BG_COLOR  = "#ffffff"
GRID_COLOR = "#e2e8f0"
FONT_COLOR = "#0f172a"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=BG_COLOR,
    plot_bgcolor="#f8fafc",
    font=dict(color=FONT_COLOR, family="Inter, sans-serif"),
    legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#e2e8f0", borderwidth=1),
    margin=dict(l=50, r=30, t=60, b=50),
)


def _dark_axes(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


# ════════════════════════════════════════════════════════════
#  TASK 1 – DATA OVERVIEW
# ════════════════════════════════════════════════════════════

def plot_feature_distributions(df: pd.DataFrame, cols: list) -> go.Figure:
    n = len(cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=cols)
    for i, col in enumerate(cols):
        r, c = divmod(i, ncols)
        fig.add_trace(
            go.Histogram(x=df[col], name=col,
                         marker_color=PALETTE[i % len(PALETTE)],
                         showlegend=False),
            row=r + 1, col=c + 1,
        )
    fig.update_layout(title="Feature Distributions", height=420, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_correlation_heatmap(df: pd.DataFrame, cols: list) -> go.Figure:
    corr = df[cols].corr()
    fig  = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmid=0,
        text=corr.round(2).values,
        texttemplate="%{text}",
    ))
    fig.update_layout(title="Feature Correlation Matrix",
                      height=480, **LAYOUT_DEFAULTS)
    return fig


# ════════════════════════════════════════════════════════════
#  TASK 2 – CLUSTERING
# ════════════════════════════════════════════════════════════

def plot_elbow(elbow_data: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Elbow (Inertia)", "Silhouette Score"])
    ks = elbow_data["k"]
    fig.add_trace(go.Scatter(x=ks, y=elbow_data["inertia"],
                             mode="lines+markers",
                             marker=dict(color=PALETTE[0], size=8),
                             name="Inertia"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=ks, y=elbow_data["silhouette"],
                             mode="lines+markers",
                             marker=dict(color=PALETTE[1], size=8),
                             name="Silhouette"),
                  row=1, col=2)
    fig.update_layout(title="Optimal k Selection", height=360,
                      **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_clusters_2d(X_pca: np.ndarray, labels: np.ndarray,
                     title: str = "Customer Segments (PCA 2-D)") -> go.Figure:
    df_plot = pd.DataFrame({
        "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
        "Cluster": [f"Cluster {l}" for l in labels],
    })
    fig = px.scatter(df_plot, x="PC1", y="PC2", color="Cluster",
                     color_discrete_sequence=PALETTE,
                     opacity=0.75, title=title)
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(height=480, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_cluster_radar(summary: pd.DataFrame) -> go.Figure:
    """Radar chart comparing cluster profiles."""
    # Normalise each feature 0-1 for radar
    normed = (summary - summary.min()) / (summary.max() - summary.min() + 1e-9)
    cats = list(normed.columns)
    fig  = go.Figure()
    for i, idx in enumerate(normed.index):
        vals = normed.loc[idx].tolist()
        vals += [vals[0]]       # close polygon
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats + [cats[0]],
            fill="toself", name=f"Cluster {idx}",
            line=dict(color=PALETTE[i]),
            fillcolor=PALETTE[i].replace(")", ",0.15)").replace("rgb", "rgba")
                if "rgb" in PALETTE[i] else PALETTE[i],
        ))
    fig.update_layout(
        polar=dict(bgcolor="#f8fafc",
                   radialaxis=dict(visible=True, gridcolor=GRID_COLOR, color=FONT_COLOR),
                   angularaxis=dict(gridcolor=GRID_COLOR, color=FONT_COLOR)),
        title="Cluster Profiles (Radar)", height=480, **LAYOUT_DEFAULTS,
    )
    return fig


def plot_cluster_bar(summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(summary.columns):
        fig.add_trace(go.Bar(
            name=col, x=[f"Cluster {c}" for c in summary.index],
            y=summary[col], marker_color=PALETTE[i % len(PALETTE)],
        ))
    fig.update_layout(barmode="group", title="Cluster Feature Means",
                      height=420, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


# ════════════════════════════════════════════════════════════
#  TASK 3 – ANOMALY DETECTION
# ════════════════════════════════════════════════════════════

def plot_anomaly_scatter(df_clean: pd.DataFrame,
                         anomaly_flags: np.ndarray) -> go.Figure:
    df_plot = df_clean[["monthly_spend", "monthly_visits"]].copy()
    df_plot["Status"] = np.where(anomaly_flags, "Anomaly", "Normal")
    fig = px.scatter(df_plot, x="monthly_visits", y="monthly_spend",
                     color="Status",
                     color_discrete_map={"Normal": PALETTE[2],
                                         "Anomaly": "#f43f5e"},
                     opacity=0.75,
                     title="Anomaly Detection: Spend vs Visits")
    fig.update_traces(marker=dict(size=7))
    fig.update_layout(height=480, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_density_histogram(log_density: np.ndarray,
                           threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=log_density, nbinsx=50,
        marker_color=PALETTE[3], name="Log Density",
    ))
    fig.add_vline(x=threshold, line_dash="dash",
                  line_color="#f43f5e",
                  annotation_text="Anomaly threshold",
                  annotation_font_color="#f43f5e")
    fig.update_layout(title="KDE Log-Density Distribution",
                      xaxis_title="Log Density", yaxis_title="Count",
                      height=360, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_mahal_distance(distances: np.ndarray,
                        threshold: float,
                        anomaly_flags: np.ndarray) -> go.Figure:
    colors = np.where(anomaly_flags, "#f43f5e", PALETTE[0])
    fig = go.Figure(go.Scatter(
        x=list(range(len(distances))), y=distances,
        mode="markers",
        marker=dict(color=colors.tolist(), size=5, opacity=0.7),
        name="Mahalanobis Distance",
    ))
    fig.add_hline(y=threshold, line_dash="dash",
                  line_color="#facc15",
                  annotation_text="Threshold")
    fig.update_layout(
        title="Mahalanobis Distance per Customer",
        xaxis_title="Customer Index", yaxis_title="Distance",
        height=400, **LAYOUT_DEFAULTS,
    )
    return _dark_axes(fig)


# ════════════════════════════════════════════════════════════
#  TASK 4 – PCA
# ════════════════════════════════════════════════════════════

def plot_explained_variance(ev: np.ndarray, cum: np.ndarray) -> go.Figure:
    pcs = [f"PC{i+1}" for i in range(len(ev))]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=pcs, y=ev * 100,
                         marker_color=PALETTE[4],
                         name="Individual %"))
    fig.add_trace(go.Scatter(x=pcs, y=cum * 100,
                             mode="lines+markers",
                             marker=dict(color=PALETTE[1], size=8),
                             name="Cumulative %"),
                  secondary_y=True)
    fig.update_yaxes(title_text="Individual Variance (%)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Variance (%)", secondary_y=True)
    fig.update_layout(title="PCA Explained Variance",
                      height=400, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_pca_scatter(X_pca: np.ndarray, labels: np.ndarray,
                     ev: np.ndarray) -> go.Figure:
    df_plot = pd.DataFrame({
        "PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
        "Cluster": [f"Cluster {l}" for l in labels],
    })
    fig = px.scatter(
        df_plot, x="PC1", y="PC2", color="Cluster",
        color_discrete_sequence=PALETTE, opacity=0.75,
        labels={"PC1": f"PC1 ({ev[0]*100:.1f}% var)",
                "PC2": f"PC2 ({ev[1]*100:.1f}% var)"},
        title="Data Projected onto First Two Principal Components",
    )
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(height=500, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_pca_loadings(components_df: pd.DataFrame) -> go.Figure:
    df = components_df.iloc[:3]          # first 3 PCs
    fig = go.Figure()
    for i, pc in enumerate(df.index):
        fig.add_trace(go.Bar(
            name=pc, x=df.columns, y=df.loc[pc],
            marker_color=PALETTE[i % len(PALETTE)],
        ))
    fig.update_layout(barmode="group", title="PCA Feature Loadings (PC1–PC3)",
                      height=400, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


def plot_variance_before_after(df_scaled: pd.DataFrame,
                               X_pca: np.ndarray,
                               n_kept: int = 2) -> go.Figure:
    """Side-by-side variance per dimension before vs after PCA."""
    before = df_scaled.var().values
    after  = X_pca.var(axis=0)[:n_kept]
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=[
                            f"Before PCA ({df_scaled.shape[1]} dims)",
                            f"After PCA ({n_kept} dims)",
                        ])
    fig.add_trace(go.Bar(x=df_scaled.columns, y=before,
                         marker_color=PALETTE[0], name="Before"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=[f"PC{i+1}" for i in range(n_kept)], y=after,
                         marker_color=PALETTE[1], name="After"),
                  row=1, col=2)
    fig.update_layout(title="Variance: Before vs After PCA",
                      height=380, **LAYOUT_DEFAULTS)
    return _dark_axes(fig)


# ════════════════════════════════════════════════════════════
#  TASK 5 – RECOMMENDATION SYSTEM
# ════════════════════════════════════════════════════════════

def plot_user_ratings_heatmap(matrix: pd.DataFrame,
                              sample_users: int = 30,
                              sample_prods: int = 30) -> go.Figure:
    sub = matrix.iloc[:sample_users, :sample_prods]
    fig = go.Figure(go.Heatmap(
        z=sub.values, x=sub.columns, y=sub.index,
        colorscale="Viridis", showscale=True,
        zmin=1, zmax=5,
    ))
    fig.update_layout(title="User–Product Rating Matrix (sample)",
                      xaxis_title="Product", yaxis_title="Customer",
                      height=500, **LAYOUT_DEFAULTS)
    return fig


def plot_recommendations(recs: pd.DataFrame, user_id: str) -> go.Figure:
    if recs.empty:
        fig = go.Figure()
        fig.add_annotation(text="No recommendations available",
                           xref="paper", yref="paper", x=0.5, y=0.5,
                           showarrow=False, font=dict(color=FONT_COLOR))
        fig.update_layout(**LAYOUT_DEFAULTS)
        return fig
    fig = go.Figure(go.Bar(
        x=recs["predicted_rating"], y=recs["product_id"],
        orientation="h",
        marker=dict(
            color=recs["predicted_rating"],
            colorscale="Teal", showscale=False,
        ),
    ))
    fig.update_layout(
        title=f"Top Recommendations for {user_id}",
        xaxis_title="Predicted Rating", yaxis_title="Product",
        height=350, **LAYOUT_DEFAULTS,
    )
    return _dark_axes(fig)
