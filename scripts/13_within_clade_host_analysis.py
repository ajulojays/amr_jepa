import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

# ============================================
# CONFIG
# ============================================

BASE_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa"
FEATURE_PATH = os.path.join(BASE_DIR, "features/unified_genome_features.parquet")
CLADE_META_PATH = "/home/samuelajulo/SENBio/Final/ITOL/Clade_metadata.txt"
OUT_DIR = os.path.join(BASE_DIR, "within_clade_analysis")

POST_YEAR = 2016

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================
# LOAD FEATURES
# ============================================

print("[1] Loading genome-level features...")
df = pd.read_parquet(FEATURE_PATH)

# Sample IDs are index → reset
df = df.reset_index().rename(columns={"index": "Sample"})

print("Shape:", df.shape)

# ============================================
# LOAD CLADE METADATA
# ============================================

print("[2] Loading clade metadata...")
clade_meta = pd.read_csv(CLADE_META_PATH, sep="\t")

clade_meta.columns = [c.strip() for c in clade_meta.columns]

if "Sample" not in clade_meta.columns or "Lineage" not in clade_meta.columns:
    raise ValueError("Clade metadata must contain 'Sample' and 'Lineage'.")

# Rename Lineage → Clade
clade_meta = clade_meta.rename(columns={"Lineage": "Clade"})

# Remove Reference
clade_meta = clade_meta[clade_meta["Sample"] != "Reference"]

# Merge
df = df.merge(clade_meta[["Sample", "Clade"]], on="Sample", how="inner")

print("After merge:", df.shape)

# Optionally remove Unassigned
df = df[df["Clade"] != "Unassigned"]

# ============================================
# CLEAN & DEFINE FEATURES
# ============================================

required_cols = ["Year", "Source", "Clade"]
for c in required_cols:
    if c not in df.columns:
        raise ValueError(f"Missing required column: {c}")

feature_cols = [
    c for c in df.columns
    if c not in required_cols + ["Sample"]
]

df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
df[feature_cols] = df[feature_cols].fillna(0).astype(np.float32)

print("Feature dimension:", len(feature_cols))

# ============================================
# ANALYSIS PER CLADE
# ============================================

clade_sep_results = []
clade_auc_results = []
feature_results = []

for clade in sorted(df["Clade"].unique()):

    print(f"\n=== {clade} ===")

    clade_df = df[df["Clade"] == clade]
    post_df = clade_df[clade_df["Year"] >= POST_YEAR]

    if post_df["Source"].nunique() < 2:
        print("Skipping (not enough host diversity)")
        continue

    human = post_df[post_df["Source"] == "Human"]
    chicken = post_df[post_df["Source"] == "Chicken"]

    if len(human) == 0 or len(chicken) == 0:
        continue

    # ----------------------------------------
    # 1️⃣ Host Manifold Distance
    # ----------------------------------------

    human_centroid = human[feature_cols].mean().values.reshape(1, -1)
    chicken_centroid = chicken[feature_cols].mean().values.reshape(1, -1)

    distance = 1 - cosine_similarity(human_centroid, chicken_centroid)[0][0]

    clade_sep_results.append({
        "Clade": clade,
        "Post2016_Host_Manifold_Distance": float(distance)
    })

    # ----------------------------------------
    # 2️⃣ Host Classifier
    # ----------------------------------------

    X = post_df[feature_cols].values
    y = (post_df["Source"] == "Human").astype(int).values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []

    for train_idx, test_idx in skf.split(X, y):
        model = LogisticRegression(max_iter=5000)
        model.fit(X[train_idx], y[train_idx])
        probs = model.predict_proba(X[test_idx])[:, 1]
        auc = roc_auc_score(y[test_idx], probs)
        aucs.append(auc)

    mean_auc = float(np.mean(aucs))

    clade_auc_results.append({
        "Clade": clade,
        "Post2016_Host_AUC": mean_auc
    })

    print("Post2016 AUC:", round(mean_auc, 3))

    # ----------------------------------------
    # 3️⃣ Feature Importance
    # ----------------------------------------

    final_model = LogisticRegression(max_iter=5000)
    final_model.fit(X, y)

    coefs = final_model.coef_[0]

    for feat, coef in zip(feature_cols, coefs):
        feature_results.append({
            "Clade": clade,
            "Feature": feat,
            "Coefficient": float(coef),
            "Abs_Coefficient": float(abs(coef))
        })

# ============================================
# SAVE OUTPUTS
# ============================================

pd.DataFrame(clade_sep_results).to_csv(
    os.path.join(OUT_DIR, "clade_post2016_host_separation.csv"),
    index=False
)

pd.DataFrame(clade_auc_results).to_csv(
    os.path.join(OUT_DIR, "clade_post2016_host_auc.csv"),
    index=False
)

pd.DataFrame(feature_results).to_csv(
    os.path.join(OUT_DIR, "clade_post2016_feature_importance.csv"),
    index=False
)

print("\nAnalysis complete.")
print("Saved to:", OUT_DIR)
