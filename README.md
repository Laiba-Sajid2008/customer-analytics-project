# 🛍️ E-Commerce Unsupervised Learning Dashboard

A complete Streamlit-based ML project applying **four unsupervised learning techniques** to analyse synthetic e-commerce customer data.

---

## 📋 Project Structure

```
ecommerce_ml_project/
├── app.py               # Main Streamlit application (UI + navigation)
├── data_generator.py    # Synthetic dataset generation & preprocessing
├── ml_models.py         # All ML logic (clustering, anomaly detection, PCA, collab filtering)
├── visualizations.py    # Plotly chart helpers
├── requirements.txt     # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The dashboard opens automatically at `http://localhost:8501`

---

## 📦 Dataset

The project uses a **synthetic dataset** generated in `data_generator.py`:

| Feature | Description |
|---|---|
| `age` | Customer age (18–70) |
| `annual_income` | Annual income ($) |
| `monthly_spend` | Avg monthly spend ($) |
| `monthly_visits` | Website visits / month |
| `avg_items_per_order` | Average basket size |
| `return_rate` | Proportion of returned items |
| `loyalty_score` | Platform loyalty score (1–100) |
| `days_since_last_purchase` | Recency metric |

**500 customers**, **50 products**, **~7,500 ratings** (sparse user-item matrix).  
~3% of customers are injected as anomalies.

---

## 🧪 Tasks Implemented

### Task 1 – Data Understanding & Preprocessing
- Inspect structure, handle missing values (median imputation), drop duplicates
- `StandardScaler` normalisation
- Feature distributions and correlation heatmap

### Task 2 – K-Means Clustering
- Elbow method + Silhouette score to select optimal k
- Cluster visualisation in 2-D (via PCA projection)
- Radar chart and bar chart for cluster profiles
- 4 customer segments: Budget / Mid-tier / Premium / Whale

### Task 3 – Anomaly Detection
- **Gaussian KDE** on spend × visits → log-density thresholding
- **Mahalanobis distance** on all 8 features for multi-dimensional outlier detection
- Scatter plot of normal vs anomalous customers

### Task 4 – PCA
- Full PCA on 8 features → explained variance per component
- 2-D projection coloured by cluster label
- Feature loadings analysis (what each PC represents)
- Before-vs-after variance comparison

### Task 5 – Collaborative Filtering
- User-item matrix from ratings data
- User-user cosine similarity
- Weighted neighbour voting for unrated products
- Sample recommendations for selectable users

### Task 6 – Reflection
- Technique comparison table (strengths/weaknesses)
- Real-world application examples
- Key quantitative insights from the run

---

## 🎨 UI Features
- Dark theme with IBM Plex Mono + Space Grotesk typography
- Interactive sidebar controls (k, anomaly %, recommendation count)
- All charts built with Plotly (interactive, zoomable)
- Tabbed layouts to keep each task organised

---

## 📌 Dependencies

| Package | Version | Purpose |
|---|---|---|
| streamlit | 1.35.0 | UI framework |
| pandas | 2.2.2 | Data manipulation |
| numpy | 1.26.4 | Numerical computing |
| scikit-learn | 1.5.0 | K-Means, PCA, scaling |
| scipy | 1.13.1 | KDE, Mahalanobis distance |
| plotly | 5.22.0 | Interactive visualisations |
| seaborn | 0.13.2 | Colour palettes |

---

## 💡 Key Insights

1. **K-Means** consistently finds 4 meaningful segments; silhouette score ≈ 0.25–0.40
2. **KDE anomaly detection** correctly flags the ~3% injected outliers
3. **PCA** compresses 8 dimensions to 2 while retaining 50%+ of variance
4. **Collaborative filtering** works despite 85%+ sparsity via mean-fill + cosine similarity
5. Spending power and loyalty are the dominant variance axes revealed by PCA

---

## 🏗️ Architecture

```
Raw Data Generation
       │
       ▼
 Preprocessing          ← Null imputation, dedup, StandardScaler
       │
       ├──► K-Means     ← Customer segmentation (Task 2)
       ├──► KDE / Mahal ← Anomaly detection (Task 3)
       ├──► PCA          ← Dimensionality reduction (Task 4)
       └──► Collab Filter ← Recommendations (Task 5)
                                    │
                                    ▼
                           Streamlit Dashboard (app.py)
```

---

## 👨‍💻 Author Notes

- All `@st.cache_data` decorators ensure data is generated once per session
- Sidebar sliders allow real-time parameter tuning without page reload
- Models are re-run on parameter change (n_clusters, anomaly threshold, n_recs)
