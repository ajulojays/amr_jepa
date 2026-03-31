#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import re

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio/Final"
PAN_FILE = os.path.join(BASE_DIR, "Panaroo_Run/results/gene_presence_absence.Rtab")
CLADE_FILE = os.path.join(BASE_DIR, "ITOL/Clade_metadata.txt")

OUT_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa/features"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_FILE = os.path.join(OUT_DIR, "pangenome_pca100.parquet")
N_COMPONENTS = 100

# =============================================================================
# LOAD CLADE METADATA (AUTHORITATIVE GENOME LIST)
# =============================================================================
print("[1/6] Loading clade metadata...")
clade_meta = pd.read_csv(CLADE_FILE, sep="\t")

# Extract only SRR IDs
clade_samples = sorted([
    str(x) for x in clade_meta.iloc[:, 0]
    if re.match(r"^SRR\d+$", str(x))
])

print(f"Total SRR genomes in clade metadata: {len(clade_samples)}")

# =============================================================================
# LOAD PANAROO GENE PRESENCE/ABSENCE MATRIX
# =============================================================================
print("[2/6] Loading Panaroo gene_presence_absence.Rtab...")
pan = pd.read_csv(PAN_FILE, sep="\t")

# First column is gene cluster ID
pan = pan.set_index(pan.columns[0])

# Transpose so rows = genomes, columns = gene clusters
pan = pan.T

print(f"Original pangenome matrix shape: {pan.shape}")

# =============================================================================
# FILTER TO CLADE SRR GENOMES ONLY
# =============================================================================
print("[3/6] Filtering to clade SRR genomes...")
pan = pan.loc[pan.index.intersection(clade_samples)]

print(f"Filtered pangenome matrix shape: {pan.shape}")

# =============================================================================
# ENSURE NUMERIC MATRIX
# =============================================================================
pan = pan.astype(np.int8)

# =============================================================================
# PCA COMPRESSION
# =============================================================================
print("[4/6] Performing PCA compression...")
pca = PCA(n_components=N_COMPONENTS, random_state=42)
pan_pca = pca.fit_transform(pan)

explained_var = pca.explained_variance_ratio_.sum()
print(f"Total explained variance (100 PCs): {explained_var:.4f}")

pan_pca_df = pd.DataFrame(
    pan_pca,
    index=pan.index,
    columns=[f"PC{i+1}" for i in range(N_COMPONENTS)]
)

# =============================================================================
# REINDEX TO FULL CLADE SAMPLE LIST (FILL MISSING WITH ZERO)
# =============================================================================
print("[5/6] Reindexing to full clade genome list...")
pan_pca_df = pan_pca_df.reindex(clade_samples).fillna(0)

print(f"Final PCA matrix shape: {pan_pca_df.shape}")

# =============================================================================
# SAVE OUTPUT
# =============================================================================
print("[6/6] Saving pangenome PCA features...")
pan_pca_df.to_parquet(OUT_FILE)

print("[DONE]")
print(f"Saved to: {OUT_FILE}")
print(pan_pca_df.head())
