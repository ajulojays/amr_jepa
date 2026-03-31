import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ============================================
# CONFIG
# ============================================

BASE_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa"
FEATURE_PATH = os.path.join(BASE_DIR, "features/unified_genome_features.parquet")
CLADE_META_PATH = "/home/samuelajulo/SENBio/Final/ITOL/Clade_metadata.txt"
OUT_DIR = os.path.join(BASE_DIR, "within_clade_analysis")

POST_YEAR = 2016
TARGET_CLADE = "Clade 3"

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================
# LOAD DATA
# ============================================

print("[1] Loading data...")
df = pd.read_parquet(FEATURE_PATH)
df = df.reset_index().rename(columns={"index": "Sample"})

clade_meta = pd.read_csv(CLADE_META_PATH, sep="\t")
clade_meta = clade_meta.rename(columns={"Lineage": "Clade"})
clade_meta = clade_meta[clade_meta["Sample"] != "Reference"]

df = df.merge(clade_meta[["Sample", "Clade"]], on="Sample", how="inner")
df = df[(df["Clade"] == TARGET_CLADE) & (df["Year"] >= POST_YEAR)]

print("Subset shape:", df.shape)

# ============================================
# Identify PC features
# ============================================

pc_features = [c for c in df.columns if c.startswith("PC")]
print("Number of PCs:", len(pc_features))

# Clean
df[pc_features] = df[pc_features].apply(pd.to_numeric, errors="coerce")
df[pc_features] = df[pc_features].fillna(0)

# ============================================
# 1️⃣ Scatter plot PC1 vs PC2
# ============================================

plt.figure(figsize=(6,6))

for host, color in zip(["Human","Chicken"], ["red","blue"]):
    sub = df[df["Source"] == host]
    plt.scatter(sub["PC1"], sub["PC2"], alpha=0.6, label=host, s=30)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"{TARGET_CLADE} Post-2016 PC1 vs PC2")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "PC1_PC2_scatter.png"), dpi=300)
plt.close()

print("Saved PC1_PC2_scatter.png")

# ============================================
# 2️⃣ Logistic regression on PCs to find driving axes
# ============================================

X = df[pc_features].values
y = (df["Source"] == "Human").astype(int).values

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = LogisticRegression(max_iter=5000)
model.fit(X, y)

coefs = model.coef_[0]

pc_importance = pd.DataFrame({
    "PC": pc_features,
    "Coefficient": coefs,
    "Abs_Coefficient": np.abs(coefs)
}).sort_values("Abs_Coefficient", ascending=False)

pc_importance.to_csv(
    os.path.join(OUT_DIR, "PC_importance_clade3.csv"),
    index=False
)

print("Saved PC_importance_clade3.csv")

print("\nTop PCs driving host separation:")
print(pc_importance.head(10))
