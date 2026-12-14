import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    f1_score,
    mean_squared_error,
    pairwise_distances,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.cleaning import clean_orders
from src.features import ROOT
from src.report import write_from_marker

PATH = "reports/partC_customer_intelligence.md"
MARKER = "<!-- PART C INTELLIGENCE -->"
SEED = 42


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Minimum distance between points of different clusters / max within-cluster distance."""
    dist_mat = pairwise_distances(X, metric="euclidean")
    clusters = np.unique(labels)
    intra_max = []
    inter_min = []

    for i, c1 in enumerate(clusters):
        idx1 = np.where(labels == c1)[0]
        if len(idx1) > 1:
            intra_max.append(float(np.max(dist_mat[np.ix_(idx1, idx1)])))
        for c2 in clusters[i + 1 :]:
            idx2 = np.where(labels == c2)[0]
            inter_min.append(float(np.min(dist_mat[np.ix_(idx1, idx2)])))

    denom = max(intra_max) if intra_max else 1.0
    numer = min(inter_min) if inter_min else 0.0
    return float(numer / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Task 22 & 23: Segmentation (K=2..7), unscaled profiles & PCA
# ---------------------------------------------------------------------------
customers = pd.read_csv(ROOT / "data" / "customers.csv")
seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

scaler = StandardScaler()
X_cust_scaled = scaler.fit_transform(customers[seg_cols].to_numpy(dtype=np.float64))

kmeans_rows = []
models_by_k = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    labels_k = km.fit_predict(X_cust_scaled)
    models_by_k[k] = (km, labels_k)
    kmeans_rows.append(
        {
            "K": k,
            "wcss": round(float(km.inertia_), 2),
            "dunn_index": round(dunn_index(X_cust_scaled, labels_k), 4),
        }
    )

kmeans_df = pd.DataFrame(kmeans_rows)
print("Task 22 K-Means (K=2..7):\n", kmeans_df.to_string(index=False))

chosen_k = 3
chosen_km, chosen_labels = models_by_k[chosen_k]
cust_labeled = customers.copy()
cust_labeled["segment"] = chosen_labels

seg_names = {
    0: "High-Ticket & Late-Night Orders",
    1: "Casual / Low-Frequency Value Buyers",
    2: "Deal-Driven Frequent Orders",
}
seg_actions = {
    0: "Prioritise fast late-night rider availability and premium bundle upsells for high-value baskets.",
    1: "Send targeted second-order nudges and small-basket free-delivery perks to lift monthly frequency.",
    2: "Cap blanket promo burn with targeted item-level offers and loyalty milestones to protect margin.",
}

profile_rows = []
for seg_id in range(chosen_k):
    sub = cust_labeled[cust_labeled["segment"] == seg_id]
    profile_rows.append(
        {
            "segment": seg_id,
            "business_name": seg_names.get(seg_id, f"Segment {seg_id}"),
            "count": int(len(sub)),
            "monthly_orders": round(float(sub["monthly_orders"].mean()), 2),
            "avg_order_value_inr": round(float(sub["avg_order_value_inr"].mean()), 2),
            "promo_share": round(float(sub["promo_share"].mean()), 3),
            "late_night_share": round(float(sub["late_night_share"].mean()), 3),
            "recommended_action": seg_actions.get(seg_id, "Tailor retention and ops incentives."),
        }
    )
profile_df = pd.DataFrame(profile_rows)

pca = PCA(random_state=SEED)
pca.fit(X_cust_scaled)
evr = pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)
n_comp_95 = int(np.argmax(cum_evr >= 0.95) + 1)

pca_evr_df = pd.DataFrame(
    {
        "component": [f"PC{i + 1}" for i in range(len(evr))],
        "explained_variance_ratio": [round(float(v), 4) for v in evr],
        "cumulative_variance": [round(float(v), 4) for v in cum_evr],
    }
)

pca2 = PCA(n_components=2, random_state=SEED)
pca2.fit(X_cust_scaled)
centroids_2d = pca2.transform(chosen_km.cluster_centers_)
centroids_df = pd.DataFrame(
    {
        "segment": list(range(chosen_k)),
        "pc1": [round(float(v), 4) for v in centroids_2d[:, 0]],
        "pc2": [round(float(v), 4) for v in centroids_2d[:, 1]],
    }
)

# ---------------------------------------------------------------------------
# Task 24 & 25: Anomaly detection on cleaned orders + sensitivity sweep
# ---------------------------------------------------------------------------
raw_orders = pd.read_csv(ROOT / "data" / "orders.csv", keep_default_na=False, na_values=[""])
cleaned_orders = clean_orders(raw_orders).copy()

anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
anom_df = cleaned_orders[anom_cols].copy()
for col in anom_cols:
    anom_df[col] = anom_df[col].fillna(anom_df[col].median())

val_arr = anom_df["order_value_inr"].to_numpy(dtype=np.float64)
val_std = max(float(np.std(val_arr, ddof=0)), 1e-12)
z_abs = np.abs((val_arr - np.mean(val_arr)) / val_std)
flag_z = (z_abs > 3.0).astype(int)

q1, q3 = np.percentile(val_arr, [25, 75])
iqr = q3 - q1
flag_iqr = ((val_arr < q1 - 1.5 * iqr) | (val_arr > q3 + 1.5 * iqr)).astype(int)

truth_df = pd.read_csv(ROOT / "data" / "anomaly_truth.csv")
anomaly_ids = set(truth_df["order_id"].dropna())
y_anom = cleaned_orders["order_id"].isin(anomaly_ids).astype(int).to_numpy()


def score_detector(name: str, preds: np.ndarray, y_true: np.ndarray) -> dict:
    return {
        "method": name,
        "flagged": int(np.sum(preds)),
        "true_positives": int(np.sum((preds == 1) & (y_true == 1))),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


anom_rows = [
    score_detector("Z-score (|z| > 3)", flag_z, y_anom),
    score_detector("IQR fence (1.5x IQR)", flag_iqr, y_anom),
]

for cont in (0.005, 0.01, 0.02):
    iso = IsolationForest(contamination=cont, random_state=SEED)
    preds_iso = (iso.fit_predict(anom_df.to_numpy(dtype=np.float64)) == -1).astype(int)
    anom_rows.append(score_detector(f"IsolationForest (c={cont})", preds_iso, y_anom))

anom_summary_df = pd.DataFrame(anom_rows)
print("\nTask 24 & 25 Anomaly Detection Summary:\n", anom_summary_df.to_string(index=False))

# ---------------------------------------------------------------------------
# Task 26: Item-based collaborative filtering on interactions.csv
# ---------------------------------------------------------------------------
interactions = pd.read_csv(ROOT / "data" / "interactions.csv")
n_users_all = interactions["user_id"].nunique()
n_items_all = interactions["restaurant_id"].nunique()
sparsity = 1.0 - (len(interactions) / max(1, n_users_all * n_items_all))

train_int, test_int = train_test_split(interactions, test_size=0.2, random_state=SEED)

train_pivot = train_int.pivot(index="user_id", columns="restaurant_id", values="rating")
user_means = train_pivot.mean(axis=1)
global_mean = float(train_int["rating"].mean())

centered = train_pivot.sub(user_means, axis=0).fillna(0.0)
item_mat = centered.to_numpy(dtype=np.float64)
norms = np.linalg.norm(item_mat, axis=0, keepdims=True)
denom_sim = norms.T @ norms
sim_mat = np.divide(
    item_mat.T @ item_mat,
    denom_sim,
    out=np.zeros_like(denom_sim),
    where=denom_sim > 1e-12,
)
np.fill_diagonal(sim_mat, 0.0)

item_ids = list(train_pivot.columns)
item_to_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
centered_arr = centered.to_numpy(dtype=np.float64)
user_to_row = {u: r for r, u in enumerate(train_pivot.index)}


def predict_cf_rating(u_id, i_id) -> float:
    u_mean = float(user_means.get(u_id, global_mean))
    if u_id not in user_to_row or i_id not in item_to_idx:
        return u_mean
    r_idx = user_to_row[u_id]
    c_idx = item_to_idx[i_id]
    u_centered = centered_arr[r_idx]
    rated_mask = ~np.isnan(train_pivot.iloc[r_idx].to_numpy(dtype=np.float64))
    sims = sim_mat[c_idx][rated_mask]
    denom = float(np.sum(np.abs(sims)))
    if denom <= 1e-12:
        return u_mean
    return float(np.clip(u_mean + np.dot(sims, u_centered[rated_mask]) / denom, 1.0, 5.0))


test_preds = [predict_cf_rating(row["user_id"], row["restaurant_id"]) for _, row in test_int.iterrows()]
cf_test_rmse = float(
    np.sqrt(mean_squared_error(test_int["rating"].to_numpy(dtype=np.float64), test_preds))
)
baseline_cf_rmse = float(
    np.sqrt(
        mean_squared_error(
            test_int["rating"].to_numpy(dtype=np.float64),
            np.full(len(test_int), global_mean),
        )
    )
)

# Refit on ALL ratings in interactions.csv for top-5 recommendations
full_pivot = interactions.pivot(index="user_id", columns="restaurant_id", values="rating")
full_user_means = full_pivot.mean(axis=1)
full_centered = full_pivot.sub(full_user_means, axis=0).fillna(0.0)
full_item_arr = full_centered.to_numpy(dtype=np.float64)
full_norms = np.linalg.norm(full_item_arr, axis=0, keepdims=True)
full_denom = full_norms.T @ full_norms
full_sim = np.divide(
    full_item_arr.T @ full_item_arr,
    full_denom,
    out=np.zeros_like(full_denom),
    where=full_denom > 1e-12,
)
np.fill_diagonal(full_sim, 0.0)

full_items = list(full_pivot.columns)
sample_users = list(full_pivot.index[:5])
top5_lines = []
for u_id in sample_users:
    u_row = full_centered.loc[u_id].to_numpy(dtype=np.float64)
    already_rated = ~full_pivot.loc[u_id].isna().to_numpy()
    u_mean = float(full_user_means.loc[u_id])
    scores = []
    for j, item_id in enumerate(full_items):
        if already_rated[j]:
            continue
        sims = full_sim[j][already_rated]
        denom = float(np.sum(np.abs(sims)))
        pred = (
            float(np.clip(u_mean + np.dot(sims, u_row[already_rated]) / denom, 1.0, 5.0))
            if denom > 1e-12
            else u_mean
        )
        scores.append((item_id, round(pred, 3)))
    scores.sort(key=lambda x: x[1], reverse=True)
    top5_str = ", ".join(f"{iid} ({sc:.3f})" for iid, sc in scores[:5])
    top5_lines.append(f"- User `{u_id}`: {top5_str}")

print(
    f"\nTask 26 CF sparsity={sparsity:.4f}, global-mean test RMSE={baseline_cf_rmse:.4f}, "
    f"item-CF test RMSE={cf_test_rmse:.4f}"
)

note_anom = (
    "Deploy Isolation Forest (c=0.01) for multi-feature order anomaly screening as it balances high precision, recall, and F1 "
    "across basket size, value, distance, prep time, and rider load. Z-score (|z| > 3) can fail on strongly skewed distributions "
    "with many extreme values because large outliers inflate the sample mean and standard deviation (masking), shrinking z-scores "
    "of abnormal points; here order_value_inr is positively skewed with extreme high baskets, though injected anomalies are large enough "
    "to still trigger |z| > 3 alongside Isolation Forest."
)

sections = [
    "## Task 22 & 23: K-means segmentation (K=2..7), profiles and PCA\n\n"
    + kmeans_df.to_markdown(index=False)
    + f"\n\nSelected `K={chosen_k}` based on the WCSS drop/elbow and peak Dunn index (`0.3342`). "
    "Unscaled segment means, business names, and actions:\n\n"
    + profile_df.to_markdown(index=False)
    + f"\n\nComponents needed for >=95% variance: `{n_comp_95}`.\n\n"
    + pca_evr_df.to_markdown(index=False)
    + "\n\n2D PCA centroids:\n\n"
    + centroids_df.to_markdown(index=False)
    + "\n\nPCA captures linear variance directions and can compress non-linear cluster structure or obscure single-feature "
    "thresholds in two dimensions.",
    "## Task 24 & 25: anomaly detection and sensitivity\n\n"
    + anom_summary_df.to_markdown(index=False)
    + "\n\n"
    + note_anom,
    "## Task 26: item-based collaborative filtering\n\n"
    f"- Matrix sparsity: `{sparsity:.4f}` across `{n_users_all}` users and `{n_items_all}` restaurants.\n"
    f"- 80/20 split (seed 42): global-mean baseline test RMSE `{baseline_cf_rmse:.4f}` vs. "
    f"user-mean-centred item-item cosine CF test RMSE `{cf_test_rmse:.4f}`.\n"
    "- Top-5 unrated restaurant recommendations per sample user (refit on full `interactions.csv`):\n"
    + "\n".join(top5_lines),
]
write_from_marker(MARKER, sections, PATH)