#!/usr/bin/env python3

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

# =========================
# PATHS
# =========================

PANAROO_MATRIX = "/home/samuelajulo/SENBio/Final/Panaroo_Run/results/gene_presence_absence.Rtab"
OUTPUT_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa/pc_gene_mapping"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# PCs of interest from your previous result
PCS_OF_INTEREST = [3, 8, 13, 14, 18, 20, 33, 65, 69]

print("[1] Loading Panaroo gene presence matrix...")

# Panaroo Rtab format:
# Rows = genes
# Columns = genomes
# Values = 0/1

gene_df = pd.read_csv(PANAROO_MATRIX, sep="\t", index_col=0)

print("Original shape (genes x genomes):", gene_df.shape)

# Transpose so:
# Rows = genomes
# Columns = genes

X = gene_df.T

print("Transposed shape (genomes x genes):", X.shape)

# Ensure numeric
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

# Standardize
print("[2] Standardizing...")
scaler = StandardScaler(with_mean=True, with_std=True)
X_scaled = scaler.fit_transform(X)

# PCA
print("[3] Running PCA...")
pca = PCA(n_components=100, random_state=42)
pca.fit(X_scaled)

components = pca.components_  # shape (100 PCs, n_genes)

gene_names = X.columns

print("[4] Extracting gene loadings...")

for pc in PCS_OF_INTEREST:

    pc_index = pc - 1
    loadings = components[pc_index]

    loading_df = pd.DataFrame({
        "Gene": gene_names,
        "Loading": loadings,
        "Abs_Loading": np.abs(loadings)
    })

    loading_df = loading_df.sort_values("Abs_Loading", ascending=False)

    out_path = os.path.join(OUTPUT_DIR, f"PC{pc}_top_genes.csv")
    loading_df.head(100).to_csv(out_path, index=False)

    print(f"Saved top genes for PC{pc} → {out_path}")

print("\nDone.")
