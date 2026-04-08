"""
data_generator.py
-----------------
Generates a realistic synthetic e-commerce dataset combining:
- Customer demographics
- Purchase/spending history
- Product interaction ratings
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

np.random.seed(42)


# ─────────────────────────────────────────────
# 1.  RAW DATA GENERATION
# ─────────────────────────────────────────────

def generate_customers(n: int = 500) -> pd.DataFrame:
    """Create customer demographic + behavioural records."""

    age = np.random.randint(18, 70, n)
    income = np.random.normal(55_000, 20_000, n).clip(15_000, 200_000)

    # Spending clusters: budget / mid / premium / whale
    cluster_labels = np.random.choice(
        ["budget", "mid", "premium", "whale"],
        size=n,
        p=[0.35, 0.30, 0.25, 0.10],
    )
    spend_map   = {"budget": (50, 20),  "mid": (200, 60),
                   "premium": (500, 100), "whale": (1500, 400)}
    visit_map   = {"budget": (2, 1),    "mid": (5, 2),
                   "premium": (8, 2),   "whale": (15, 5)}
    items_map   = {"budget": (1.5, 0.5), "mid": (3, 1),
                   "premium": (5, 1.5),  "whale": (10, 3)}
    returns_map = {"budget": 0.30, "mid": 0.15, "premium": 0.10, "whale": 0.05}

    monthly_spend, monthly_visits, avg_items, return_rate = [], [], [], []
    for c in cluster_labels:
        mu, sd = spend_map[c];   monthly_spend.append(max(0, np.random.normal(mu, sd)))
        mu, sd = visit_map[c];   monthly_visits.append(max(1, int(np.random.normal(mu, sd))))
        mu, sd = items_map[c];   avg_items.append(max(1, np.random.normal(mu, sd)))
        return_rate.append(returns_map[c])

    # Inject ~3 % anomalies
    n_anom = max(1, int(n * 0.03))
    anom_idx = np.random.choice(n, n_anom, replace=False)
    for i in anom_idx:
        monthly_spend[i]  = np.random.uniform(5_000, 20_000)
        monthly_visits[i] = np.random.randint(50, 150)
        avg_items[i]      = np.random.uniform(30, 80)

    df = pd.DataFrame({
        "customer_id":    [f"C{i:04d}" for i in range(1, n + 1)],
        "age":            age,
        "annual_income":  income.round(2),
        "monthly_spend":  np.round(monthly_spend, 2),
        "monthly_visits": monthly_visits,
        "avg_items_per_order": np.round(avg_items, 2),
        "return_rate":    np.round(return_rate, 2),
        "loyalty_score":  np.random.randint(1, 101, n),
        "days_since_last_purchase": np.random.randint(1, 365, n),
        "true_segment":   cluster_labels,          # kept for reference
        "is_anomaly":     [i in anom_idx for i in range(n)],
    })

    # Add a few NaN values to practise imputation
    for col in ["monthly_spend", "loyalty_score", "return_rate"]:
        mask = np.random.choice([True, False], size=n, p=[0.02, 0.98])
        df.loc[mask, col] = np.nan

    return df


def generate_ratings(customers: pd.DataFrame,
                     n_products: int = 50) -> pd.DataFrame:
    """Create a sparse user-product rating matrix (1-5 stars)."""
    cust_ids = customers["customer_id"].tolist()
    prod_ids = [f"P{i:03d}" for i in range(1, n_products + 1)]

    rows = []
    for cid in cust_ids:
        # Each customer rates ~15 % of products on average
        rated = np.random.choice(prod_ids,
                                 size=np.random.randint(3, 18),
                                 replace=False)
        for pid in rated:
            rows.append({
                "customer_id": cid,
                "product_id":  pid,
                "rating":      np.random.randint(1, 6),
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 2.  PREPROCESSING
# ─────────────────────────────────────────────

FEATURE_COLS = [
    "age", "annual_income", "monthly_spend",
    "monthly_visits", "avg_items_per_order",
    "return_rate", "loyalty_score", "days_since_last_purchase",
]


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Returns
    -------
    df_clean   : cleaned DataFrame (NaN filled, duplicates dropped)
    df_scaled  : scaled feature matrix
    scaler     : fitted StandardScaler
    """
    df_clean = df.copy()

    # Drop duplicates
    before = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    dropped  = before - len(df_clean)

    # Impute missing values with median
    for col in FEATURE_COLS:
        if df_clean[col].isna().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(df_clean[FEATURE_COLS])
    df_scaled = pd.DataFrame(X_scaled, columns=FEATURE_COLS,
                             index=df_clean.index)

    return df_clean, df_scaled, scaler, dropped


# ─────────────────────────────────────────────
# 3.  CONVENIENCE LOADER
# ─────────────────────────────────────────────

def load_data() -> tuple:
    customers = generate_customers(500)
    ratings   = generate_ratings(customers, 50)
    df_clean, df_scaled, scaler, dropped = preprocess(customers)
    return customers, df_clean, df_scaled, scaler, ratings, dropped
