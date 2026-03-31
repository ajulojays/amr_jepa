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
df = df.reset_index().rename(columns={"index": "Sample"})

clade_meta = pd.read_csv(CLADE_META_PATH, sep="\t")
clade_meta = clade_meta.rename(columns={"Lineage": "Clade"})
clade_meta = clade_meta[clade_meta["Sample"] != "Reference"]

df = df.merge(clade_meta[["Sample", "Clade"]], on="Sample", how="inner")
df = df[df["Clade"] != "Unassigned"]

# --------------------------------------------
# Identify feature groups
# --------------------------------------------

all_features = [c for c in df.columns if c not in ["Sample", "Year", "Source", "Clade"]]

pc_features = [c for c in all_features if c.startswith("PC")]
kmer_features = [c for c in all_features if c.isdigit()]
amr_features = [
    "aph(3'')-Ib","blaTEM","blaTEM-1","gyrA_D87G","gyrA_D87N",
    "gyrA_D87Y","gyrA_S83Y","mdsA","mdsB","qnrB19","sul2","tet(A)"
]
amr_features = [c for c in amr_features if c in df.columns]

non_amr_features = [c for c in all_features if c not in amr_features]

print("PC:", len(pc_features), "| k-mer:", len(kmer_features), "| AMR:", len(amr_features))

# ============================================
# Utility function
# ============================================

def compute_auc(sub_df, feature_list, permute_within_year=False):

    if sub_df["Source"].nunique() < 2:
        return np.nan

    X = sub_df[feature_list].apply(pd.to_numeric, errors="coerce").fillna(0).values
    y = (sub_df["Source"] == "Human").astype(int).values

    if permute_within_year:
        y_perm = np.zeros_like(y)
        for yr in sub_df["Year"].unique():
            idx = sub_df["Year"] == yr
            y_perm[idx] = np.random.permutation(y[idx])
        y = y_perm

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

    return float(np.mean(aucs))

# ============================================
# RUN PER CLADE
# ============================================

results = []

for clade in sorted(df["Clade"].unique()):

    print(f"\n=== {clade} ===")

    sub_df = df[(df["Clade"] == clade) & (df["Year"] >= POST_YEAR)]

    if sub_df["Source"].nunique() < 2:
        print("Skipping (not enough host diversity)")
        continue

    auc_full = compute_auc(sub_df, non_amr_features)
    auc_pc = compute_auc(sub_df, pc_features)
    auc_kmer = compute_auc(sub_df, kmer_features)
    auc_perm = compute_auc(sub_df, non_amr_features, permute_within_year=True)

    print("Full:", round(auc_full, 3),
          "| PC:", round(auc_pc, 3),
          "| k-mer:", round(auc_kmer, 3),
          "| Permuted:", round(auc_perm, 3))

    results.append({
        "Clade": clade,
        "Full_No_AMR_AUC": auc_full,
        "PC_only_AUC": auc_pc,
        "kmer_only_AUC": auc_kmer,
        "Year_permuted_AUC": auc_perm
    })

# ============================================
# SAVE
# ============================================

results_df = pd.DataFrame(results)
results_df.to_csv(
    os.path.join(OUT_DIR, "robustness_all_clades.csv"),
    index=False
)

print("\nSaved:", os.path.join(OUT_DIR, "robustness_all_clades.csv"))
