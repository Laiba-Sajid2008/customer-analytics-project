"""
app.py  –  E-Commerce Unsupervised Learning Dashboard
======================================================
Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd

# ── page config (MUST be first Streamlit call) ─────────────
st.set_page_config(
    page_title="E-Commerce ML Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── project modules ────────────────────────────────────────
from data_generator import load_data, FEATURE_COLS
from ml_models import (
    compute_elbow, fit_kmeans, cluster_summary,
    detect_anomalies_kde, detect_anomalies_mahal,
    apply_pca, components_df,
    build_user_item_matrix, _cosine_sim_users,
    batch_recommend,
)
from visualizations import (
    plot_feature_distributions, plot_correlation_heatmap,
    plot_elbow, plot_clusters_2d, plot_cluster_radar, plot_cluster_bar,
    plot_anomaly_scatter, plot_density_histogram, plot_mahal_distance,
    plot_explained_variance, plot_pca_scatter, plot_pca_loadings,
    plot_variance_before_after,
    plot_user_ratings_heatmap, plot_recommendations,
)

# ══════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg:      #f8fafc;
  --surface: #ffffff;
  --border:  #e2e8f0;
  --accent1: #2563eb;
  --accent2: #7c3aed;
  --accent3: #059669;
  --danger:  #dc2626;
  --text:    #0f172a;
  --muted:   #64748b;
}

html, body, [class*="css"] { background-color: var(--bg) !important; color: var(--text) !important; }
.main { background: var(--bg) !important; }
section[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 2px solid var(--border); }
h1, h2, h3, h4 { font-family: 'Inter', sans-serif !important; color: var(--text) !important; }
p, li, span, label, div { color: var(--text) !important; }
code, pre, .stCode { font-family: 'IBM Plex Mono', monospace !important; background: #f1f5f9 !important; color: #1e293b !important; }

/* Sidebar text */
section[data-testid="stSidebar"] * { color: var(--text) !important; }
section[data-testid="stSidebar"] .stRadio label { color: var(--text) !important; font-weight: 500; }

/* Streamlit native elements */
.stSelectbox label, .stSlider label, .stRadio label { color: var(--text) !important; font-weight: 600 !important; }
.stDataFrame { border: 1px solid var(--border) !important; border-radius: 8px; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
[data-testid="stMarkdownContainer"] li { color: var(--text) !important; }

.metric-card {
  background: var(--surface);
  border: 1.5px solid var(--border);
  border-radius: 12px;
  padding: 18px 22px;
  margin-bottom: 10px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.metric-value { font-size: 2rem; font-weight: 700; color: var(--accent1); font-family: 'IBM Plex Mono', monospace; }
.metric-label { font-size: 0.78rem; color: var(--muted) !important; text-transform: uppercase; letter-spacing: 0.08em; }

.task-header {
  background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
  border-left: 4px solid var(--accent1);
  padding: 14px 20px;
  border-radius: 0 10px 10px 0;
  margin-bottom: 20px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.task-header h2 { margin: 0 !important; font-size: 1.3rem !important; color: var(--text) !important; }
.task-header p  { margin: 4px 0 0 !important; color: var(--muted) !important; font-size: 0.85rem; }

.insight-box {
  background: #eff6ff;
  border: 1.5px solid #bfdbfe;
  border-radius: 10px;
  padding: 14px 18px;
  margin: 12px 0;
  font-size: 0.88rem;
  line-height: 1.6;
  color: #1e3a5f !important;
}
.insight-box b { color: var(--accent1) !important; }

.anomaly-box {
  background: #fef2f2;
  border: 1.5px solid #fecaca;
  border-radius: 10px;
  padding: 14px 18px;
  margin: 12px 0;
  color: #7f1d1d !important;
}
.anomaly-box b { color: var(--danger) !important; }

.tag {
  display: inline-block;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 20px;
  padding: 2px 10px;
  font-size: 0.75rem;
  margin: 2px;
  color: var(--accent1) !important;
}

/* Tab styling */
[data-baseweb="tab"] { font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; color: var(--text) !important; }
[data-baseweb="tab-list"] { background: var(--bg) !important; border-bottom: 2px solid var(--border); }
div[data-testid="stExpander"] { border: 1.5px solid var(--border) !important; border-radius: 10px; background: var(--surface); }

/* Divider */
hr { border-color: var(--border) !important; }

/* Table */
thead tr th { background: #f1f5f9 !important; color: var(--text) !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  DATA LOADING  (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def get_data():
    return load_data()


@st.cache_data(show_spinner=False)
def get_elbow():
    _, _, df_scaled, _, _, _ = get_data()
    return compute_elbow(df_scaled.values)


@st.cache_data(show_spinner=False)
def get_pca_full():
    _, _, df_scaled, _, _, _ = get_data()
    return apply_pca(df_scaled.values)


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🛍️ ML Dashboard")
    st.caption("E-Commerce Unsupervised Learning")
    st.divider()

    page = st.radio(
        "Navigate",
        ["🏠 Overview & Data",
         "📊 Task 2 · Clustering",
         "🚨 Task 3 · Anomaly Detection",
         "🔬 Task 4 · PCA",
         "🤝 Task 5 · Recommendations",
         "💡 Task 6 · Reflection"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("**Settings**")
    n_clusters = st.slider("K-Means clusters", 2, 10, 4)
    anom_pct   = st.slider("Anomaly threshold (%)", 1, 10, 2)
    n_recs     = st.slider("Recommendations per user", 3, 10, 5)


# ══════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════
with st.spinner("Loading data & running models…"):
    customers, df_clean, df_scaled, scaler, ratings, dropped = get_data()
    elbow_data = get_elbow()
    pca_full, X_pca_full, ev_full, cum_full = get_pca_full()

# Run models with sidebar settings
km_model, labels, sil_score = fit_kmeans(df_scaled.values, n_clusters)
summary = cluster_summary(df_clean, labels, FEATURE_COLS)

anom_flags_kde, log_density, threshold_kde = detect_anomalies_kde(
    df_clean, FEATURE_COLS, anom_pct)
anom_flags_mah, mah_dist, threshold_mah = detect_anomalies_mahal(
    df_scaled, 100 - anom_pct)

pca2, X_pca2, ev2, cum2 = apply_pca(df_scaled.values, 2)
comp_df = components_df(pca_full, FEATURE_COLS)

matrix = build_user_item_matrix(ratings)
sim_df = _cosine_sim_users(matrix)
sample_users = matrix.index[:3].tolist()
all_recs = batch_recommend(matrix, sim_df, sample_users, n_recs)


# ══════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW & DATA
# ══════════════════════════════════════════════════════════════
if page == "🏠 Overview & Data":
    st.markdown('<div class="task-header"><h2>🏠 Data Understanding & Preprocessing</h2>'
                '<p>Task 1 · Load, clean, normalise, and explore the synthetic e-commerce dataset.</p></div>',
                unsafe_allow_html=True)

    # KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        ("500", "Customers"),
        (str(len(ratings)), "Rating records"),
        ("50", "Products"),
        (str(dropped), "Duplicates dropped"),
        (str(customers[FEATURE_COLS].isna().sum().sum()), "Missing values filled"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4, c5], kpis):
        col.markdown(f'<div class="metric-card">'
                     f'<div class="metric-value">{val}</div>'
                     f'<div class="metric-label">{lbl}</div></div>',
                     unsafe_allow_html=True)

    st.markdown("#### Raw data sample")
    st.dataframe(df_clean.head(10).style.format(precision=2),
                 use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["📈 Distributions", "🔗 Correlations", "📋 Stats"])

    with tab1:
        st.plotly_chart(plot_feature_distributions(df_clean, FEATURE_COLS),
                        use_container_width=True)

    with tab2:
        st.plotly_chart(plot_correlation_heatmap(df_clean, FEATURE_COLS),
                        use_container_width=True)

    with tab3:
        st.dataframe(df_clean[FEATURE_COLS].describe().round(2),
                     use_container_width=True)

    st.markdown('<div class="insight-box">💡 <b>Why preprocessing matters:</b><br>'
                'Unsupervised algorithms such as K-Means and PCA rely on <i>distance metrics</i> '
                'and <i>variance</i>. Features on very different scales (e.g. annual_income ∈ [15k, 200k] '
                'vs return_rate ∈ [0, 0.3]) would dominate the geometry. StandardScaler centres every '
                'feature at μ=0 with σ=1, giving each dimension equal weight. Missing values are imputed '
                'with the column median (robust to outliers) to avoid information loss.</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: CLUSTERING
# ══════════════════════════════════════════════════════════════
elif page == "📊 Task 2 · Clustering":
    st.markdown('<div class="task-header"><h2>📊 Customer Segmentation · K-Means</h2>'
                '<p>Task 2 · Identify distinct customer groups based on behavioural patterns.</p></div>',
                unsafe_allow_html=True)

    # Optimal k
    tab1, tab2, tab3, tab4 = st.tabs(["📐 Optimal k", "🗺️ Clusters 2-D",
                                       "📡 Radar", "📊 Feature Means"])
    with tab1:
        st.plotly_chart(plot_elbow(elbow_data), use_container_width=True)
        best_k = int(np.argmax(elbow_data["silhouette"])) + 2
        st.markdown(f'<div class="insight-box">The <b>Elbow method</b> looks for the k where inertia '
                    f'stops falling sharply. The <b>Silhouette score</b> (range −1 → 1) measures cohesion '
                    f'vs separation; the peak occurs at <b>k={best_k}</b>. '
                    f'Current silhouette with k={n_clusters}: <b>{sil_score:.3f}</b></div>',
                    unsafe_allow_html=True)

    with tab2:
        st.plotly_chart(plot_clusters_2d(X_pca2, labels), use_container_width=True)

    with tab3:
        st.plotly_chart(plot_cluster_radar(summary), use_container_width=True)

    with tab4:
        st.plotly_chart(plot_cluster_bar(summary), use_container_width=True)

    st.markdown("#### Cluster Summary Table")
    st.dataframe(summary.style.format(precision=2)
                 .background_gradient(cmap="Blues", axis=None),
                 use_container_width=True)

    # Interpretations
    st.markdown("#### 🔍 Cluster Interpretations")
    cluster_names = {
        0: ("Budget Shoppers", "#38bdf8",
            "Low spend, few visits, high return rate. Price-sensitive customers who buy infrequently."),
        1: ("Engaged Mid-Tier", "#818cf8",
            "Moderate spend and visits. Balanced behaviour – the 'average' customer."),
        2: ("Premium Buyers", "#34d399",
            "High spend, high loyalty. Quality-focused, low return rate."),
        3: ("Power / Whale Users", "#f59e0b",
            "Extremely high spend and visit frequency. VIP segment driving outsized revenue."),
    }
    cols = st.columns(min(n_clusters, 4))
    for i in range(n_clusters):
        name, color, desc = cluster_names.get(i, (f"Cluster {i}", "#94a3b8", ""))
        count = int((labels == i).sum())
        cols[i % 4].markdown(
            f'<div class="metric-card" style="border-color:{color}">'
            f'<div class="metric-value" style="color:{color}">{count}</div>'
            f'<div class="metric-label">Cluster {i} · {name}</div>'
            f'<p style="font-size:0.8rem;color:#94a3b8;margin-top:6px">{desc}</p></div>',
            unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════
elif page == "🚨 Task 3 · Anomaly Detection":
    st.markdown('<div class="task-header"><h2>🚨 Anomaly Detection · Density Estimation</h2>'
                '<p>Task 3 · Detect customers with unusual purchasing / interaction patterns.</p></div>',
                unsafe_allow_html=True)

    n_kde = int(anom_flags_kde.sum())
    n_mah = int(anom_flags_mah.sum())

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#f43f5e">{n_kde}</div>'
                f'<div class="metric-label">KDE anomalies</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#f43f5e">{n_mah}</div>'
                f'<div class="metric-label">Mahalanobis anomalies</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-value">{anom_pct}%</div>'
                f'<div class="metric-label">Threshold percentile</div></div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🌐 KDE Scatter", "📊 Density Histogram",
                                  "📏 Mahalanobis Distance"])
    with tab1:
        st.plotly_chart(plot_anomaly_scatter(df_clean, anom_flags_kde),
                        use_container_width=True)
    with tab2:
        st.plotly_chart(plot_density_histogram(log_density, threshold_kde),
                        use_container_width=True)
    with tab3:
        st.plotly_chart(plot_mahal_distance(mah_dist, threshold_mah, anom_flags_mah),
                        use_container_width=True)

    st.markdown("#### 🚨 Anomalous Customer Profiles")
    anom_df = df_clean[anom_flags_kde][
        ["customer_id", "monthly_spend", "monthly_visits",
         "avg_items_per_order", "annual_income"]].head(15)
    st.dataframe(anom_df.style.format(precision=2)
                 .applymap(lambda _: "color:#f43f5e"),
                 use_container_width=True)

    st.markdown('<div class="anomaly-box">🔴 <b>Why are these anomalies?</b><br>'
                'These customers exhibit <i>combinations</i> of feature values that fall in the extreme '
                'low-density region of the joint distribution – e.g. extremely high monthly_spend AND '
                'very high visit frequency simultaneously. Such behaviour may indicate: '
                '<b>fraudulent accounts</b>, <b>resellers/bots</b>, or genuine <b>VIP whale customers</b> '
                'warranting white-glove treatment.</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: PCA
# ══════════════════════════════════════════════════════════════
elif page == "🔬 Task 4 · PCA":
    st.markdown('<div class="task-header"><h2>🔬 Dimensionality Reduction · PCA</h2>'
                '<p>Task 4 · Compress 8-dimensional customer data while preserving maximum variance.</p></div>',
                unsafe_allow_html=True)

    n_to_keep = int(np.searchsorted(cum_full, 0.90)) + 1
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f'<div class="metric-card"><div class="metric-value">8</div>'
                f'<div class="metric-label">Original dims</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#34d399">{n_to_keep}</div>'
                f'<div class="metric-label">Dims for 90% variance</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="metric-card"><div class="metric-value">{ev_full[0]*100:.1f}%</div>'
                f'<div class="metric-label">PC1 variance</div></div>', unsafe_allow_html=True)
    c4.markdown(f'<div class="metric-card"><div class="metric-value">{ev2.sum()*100:.1f}%</div>'
                f'<div class="metric-label">PC1+PC2 variance</div></div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📉 Explained Variance", "🗺️ 2-D Projection",
                                        "📋 Loadings", "↔️ Before vs After"])
    with tab1:
        st.plotly_chart(plot_explained_variance(ev_full, cum_full),
                        use_container_width=True)
    with tab2:
        st.plotly_chart(plot_pca_scatter(X_pca2, labels, ev2),
                        use_container_width=True)
    with tab3:
        st.plotly_chart(plot_pca_loadings(comp_df), use_container_width=True)
        st.markdown("**Feature Loadings Table (PC1–PC3)**")
        st.dataframe(comp_df.head(3).style.format(precision=3)
                     .background_gradient(cmap="RdBu", axis=None),
                     use_container_width=True)
    with tab4:
        st.plotly_chart(plot_variance_before_after(df_scaled, X_pca_full, 2),
                        use_container_width=True)

    st.markdown('<div class="insight-box">💡 <b>Reading PCA:</b><br>'
                'Each Principal Component is a linear combination of original features, ordered by variance captured. '
                '<b>PC1</b> typically captures the overall spending power axis (monthly_spend, income, items). '
                '<b>PC2</b> contrasts loyalty & recency vs return_rate. '
                f'Together PC1+PC2 retain <b>{ev2.sum()*100:.1f}%</b> of information from all 8 features, '
                f'enabling 2-D visualisation with minimal loss.</div>',
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════
elif page == "🤝 Task 5 · Recommendations":
    st.markdown('<div class="task-header"><h2>🤝 Recommendation System · Collaborative Filtering</h2>'
                '<p>Task 5 · Personalised product suggestions based on user-user similarity.</p></div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="metric-card"><div class="metric-value">{len(matrix)}</div>'
                f'<div class="metric-label">Users with ratings</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="metric-card"><div class="metric-value">{len(matrix.columns)}</div>'
                f'<div class="metric-label">Products</div></div>', unsafe_allow_html=True)
    sparsity = 1 - ratings.shape[0] / (len(matrix) * len(matrix.columns))
    c3.markdown(f'<div class="metric-card"><div class="metric-value">{sparsity:.1%}</div>'
                f'<div class="metric-label">Matrix sparsity</div></div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🗺️ Rating Matrix", "🎯 Recommendations"])

    with tab1:
        st.plotly_chart(plot_user_ratings_heatmap(matrix), use_container_width=True)
        st.markdown('<div class="insight-box">💡 <b>Collaborative Filtering intuition:</b><br>'
                    '"Users who liked similar products in the past will likely like similar products in the future." '
                    'We compute cosine similarity between every pair of users based on their rating vectors '
                    '(NaN → mean-imputed). For a target user, we find the top-N most similar neighbours, then '
                    'predict ratings for unrated products via a weighted average of neighbour ratings.</div>',
                    unsafe_allow_html=True)

    with tab2:
        col_left, col_right = st.columns([1, 2])
        with col_left:
            chosen_user = st.selectbox("Select user", matrix.index[:50].tolist())
            custom_recs = all_recs.get(
                chosen_user,
                batch_recommend(matrix, sim_df, [chosen_user], n_recs).get(chosen_user,
                                                                             pd.DataFrame())
            )
            if chosen_user not in all_recs:
                custom_recs = batch_recommend(matrix, sim_df,
                                              [chosen_user], n_recs)[chosen_user]
            st.markdown("**Already rated:**")
            rated_prods = matrix.loc[chosen_user].dropna().sort_values(ascending=False)
            for pid, r in rated_prods.head(8).items():
                stars = "⭐" * int(r)
                st.markdown(f"`{pid}` {stars}")

        with col_right:
            st.plotly_chart(plot_recommendations(custom_recs, chosen_user),
                            use_container_width=True)
            if not custom_recs.empty:
                st.markdown("**Recommended products:**")
                st.dataframe(custom_recs.style.format({"predicted_rating": "{:.2f}"}),
                             use_container_width=True)

        st.divider()
        st.markdown("#### Sample Recommendations for 3 Users")
        ucols = st.columns(3)
        for i, uid in enumerate(sample_users):
            with ucols[i]:
                st.markdown(f"**{uid}**")
                rec_df = all_recs[uid]
                if rec_df.empty:
                    st.info("No recs available")
                else:
                    for _, row in rec_df.iterrows():
                        st.markdown(
                            f'<span class="tag">{row["product_id"]}</span> '
                            f'<span style="color:#38bdf8">{row["predicted_rating"]:.2f}★</span>',
                            unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: REFLECTION
# ══════════════════════════════════════════════════════════════
elif page == "💡 Task 6 · Reflection":
    st.markdown('<div class="task-header"><h2>💡 Analysis & Reflection</h2>'
                '<p>Task 6 · Key insights, comparisons, and real-world applications.</p></div>',
                unsafe_allow_html=True)

    st.markdown("## 🔍 How Unsupervised Learning Uncovered Hidden Patterns")
    st.markdown("""
We started with **raw customer behaviour data** — no labels, no ground truth.  
Through four complementary unsupervised techniques, we systematically extracted structure:

| Technique | What it revealed |
|---|---|
| **K-Means** | 4 distinct customer segments with different spending & loyalty profiles |
| **KDE / Mahalanobis** | ~2–3 % of customers are statistical outliers (potential fraud or VIPs) |
| **PCA** | 2 components capture >50 % of variance; spending power & loyalty are the dominant axes |
| **Collaborative Filtering** | Users with similar rating patterns enable personalised recommendations |
""")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📊 Technique Comparison")
        st.markdown("""
**K-Means Clustering**  
✅ Fast, interpretable, scales well  
⚠️ Assumes spherical clusters, sensitive to k choice  

**Density Estimation (KDE / Mahalanobis)**  
✅ No distributional assumptions; works in any dimension  
⚠️ KDE bandwidth selection is critical; Mahalanobis needs invertible covariance  

**PCA**  
✅ Lossless compression, noise reduction, enables 2-D visualisation  
⚠️ Linear method; components may lack intuitive meaning  

**Collaborative Filtering**  
✅ No domain knowledge needed; improves with more data  
⚠️ Cold-start problem; struggles with sparse matrices  
""")

    with col2:
        st.markdown("### 🌍 Real-World Applications")
        apps = [
            ("🛒 Retail / E-Commerce",
             "Segment customers for targeted campaigns, detect fraudulent orders, recommend products (Amazon, Zalando)"),
            ("🏦 Banking / FinTech",
             "Anomaly detection for transaction fraud, customer lifetime-value segmentation"),
            ("🎵 Streaming",
             "Collaborative filtering powers Spotify's Discover Weekly and Netflix's recommendation engine"),
            ("🏥 Healthcare",
             "Patient segmentation, anomalous lab-result detection, drug interaction discovery"),
            ("📱 SaaS / Product",
             "User journey clustering, feature-usage PCA to prioritise roadmap"),
        ]
        for icon_title, desc in apps:
            st.markdown(
                f'<div class="insight-box"><b>{icon_title}</b><br>'
                f'<span style="font-size:0.85rem;color:#94a3b8">{desc}</span></div>',
                unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📝 Key Insights from This Dataset")
    insights = [
        f"K-Means (k={n_clusters}) achieved a silhouette score of **{sil_score:.3f}**, "
        "indicating reasonably well-separated clusters.",
        f"Approximately **{anom_flags_kde.sum()} customers ({anom_flags_kde.mean()*100:.1f}%)** "
        "were flagged as anomalies via KDE — consistent with the 3 % injected during generation.",
        f"Just **{int(np.searchsorted(cum_full, 0.90)) + 1} principal components** explain "
        f"≥ 90 % of variance, reducing dimensionality from 8 → {int(np.searchsorted(cum_full, 0.90)) + 1}.",
        "The rating matrix is highly sparse (>85 %), a classic collaborative-filtering challenge "
        "mitigated by mean imputation before similarity computation.",
        "Spending power (monthly_spend, avg_items) and customer loyalty (loyalty_score, days_since) "
        "are the two dominant axes revealed by PCA loadings.",
    ]
    for ins in insights:
        st.markdown(f"- {ins}")

    st.markdown("---")
    st.markdown("### 🏗️ Pipeline Architecture")
    st.markdown("""
```
Raw Data Generation
       │
       ▼
 Preprocessing          ← Handle nulls, duplicates, StandardScaler
       │
       ├──► K-Means     ← Customer segmentation
       │
       ├──► KDE / Mahal ← Anomaly detection  
       │
       ├──► PCA          ← Dimensionality reduction & visualisation
       │
       └──► Collab. Filter ← Personalised recommendations
```
""")
