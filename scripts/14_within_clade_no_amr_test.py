import os
import numpy as np
import pandas as pd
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
# LOAD DATA
# ============================================

print("[1] Loading genome features...")
df = pd.read_parquet(FEATURE_PATH)

# Sample IDs are index
df = df.reset_index().rename(columns={"index": "Sample"})

print("Shape:", df.shape)

print("[2] Loading clade metadata...")
clade_meta = pd.read_csv(CLADE_META_PATH, sep="\t")
clade_meta.columns = [c.strip() for c in clade_meta.columns]
clade_meta = clade_meta.rename(columns={"Lineage": "Clade"})
clade_meta = clade_meta[clade_meta["Sample"] != "Reference"]

df = df.merge(clade_meta[["Sample", "Clade"]], on="Sample", how="inner")

# Remove Unassigned
df = df[df["Clade"] != "Unassigned"]

# ============================================
# IDENTIFY AMR COLUMNS
# ============================================

# Known AMR columns (explicit genes in your dataset)
amr_cols = [
    "aph(3'')-Ib",
    "blaTEM",
    "blaTEM-1",
    "gyrA_D87G",
    "gyrA_D87N",
    "gyrA_D87Y",
    "gyrA_S83Y",
    "mdsA",
    "mdsB",
    "qnrB19",
    "sul2",
    "tet(A)"
]

# Keep only columns that actually exist
amr_cols = [c for c in amr_cols if c in df.columns]

print("Removing AMR columns:", amr_cols)

# ============================================
# DEFINE FEATURE SET (NO AMR)
# ============================================

required_cols = ["Year", "Source", "Clade", "Sample"]

feature_cols = [
    c for c in df.columns
    if c not in required_cols + amr_cols
]

df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
df[feature_cols] = df[feature_cols].fillna(0).astype(np.float32)

print("Feature dimension (no AMR):", len(feature_cols))

# ============================================
# ANALYSIS PER CLADE
# ============================================

results = []

for clade in sorted(df["Clade"].unique()):

    print(f"\n=== {clade} (No AMR) ===")

    clade_df = df[df["Clade"] == clade]
    post_df = clade_df[clade_df["Year"] >= POST_YEAR]

    if post_df["Source"].nunique() < 2:
        print("Skipping (not enough host diversity)")
        continue

    human = post_df[post_df["Source"] == "Human"]
    chicken = post_df[post_df["Source"] == "Chicken"]

    if len(human) == 0 or len(chicken) == 0:
        continue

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

    print("Post2016 AUC (no AMR):", round(mean_auc, 3))

    results.append({
        "Clade": clade,
        "Post2016_AUC_No_AMR": mean_auc
    })

# ============================================
# SAVE RESULTS
# ============================================

pd.DataFrame(results).to_csv(
    os.path.join(OUT_DIR, "clade_post2016_host_auc_no_amr.csv"),
    index=False
)

print("\nDone.")
print("Saved:", os.path.join(OUT_DIR, "clade_post2016_host_auc_no_amr.csv"))
