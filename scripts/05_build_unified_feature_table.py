#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
FEATURE_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/features")
MASTER_FILE = os.path.join(BASE_DIR, "ML/data_processed/master_training_table.tsv")
CLADE_FILE = os.path.join(BASE_DIR, "Final/ITOL/Clade_metadata.txt")

OUT_FILE = os.path.join(FEATURE_DIR, "unified_genome_features.parquet")

# =============================================================================
# LOAD CLADE METADATA (SRR ONLY)
# =============================================================================
print("[1/7] Loading clade metadata...")

clade = pd.read_csv(CLADE_FILE, sep="\t")

# First column contains sample IDs
srr_ids = clade.iloc[:, 0].astype(str)
srr_ids = srr_ids[srr_ids.str.startswith("SRR")].tolist()

print("SRR genomes in clade metadata:", len(srr_ids))

# =============================================================================
# LOAD MASTER METADATA
# =============================================================================
print("[2/7] Loading master metadata...")

meta = pd.read_csv(MASTER_FILE, sep="\t", low_memory=False)

meta = meta[meta["Sample"].isin(srr_ids)].copy()
meta = meta.set_index("Sample")

meta = meta[["Year", "Source3"]]

print("Metadata after SRR filter:", meta.shape)

# =============================================================================
# LOAD FEATURE BLOCKS
# =============================================================================
print("[3/7] Loading feature blocks...")

kmer = np.load(os.path.join(FEATURE_DIR, "kmer512.npy"))
amr_df = pd.read_parquet(os.path.join(FEATURE_DIR, "amr_binary_matrix.parquet"))
pan_df = pd.read_parquet(os.path.join(FEATURE_DIR, "pangenome_pca100.parquet"))

print("Kmer raw shape:", kmer.shape)
print("AMR shape:", amr_df.shape)
print("Pan PCA shape:", pan_df.shape)

# =============================================================================
# ASSIGN SRR IDS TO KMER MATRIX
# =============================================================================
print("[4/7] Assigning SRR IDs to k-mer matrix...")

if len(srr_ids) != kmer.shape[0]:
    raise ValueError(
        f"Mismatch between SRR list ({len(srr_ids)}) "
        f"and kmer rows ({kmer.shape[0]})"
    )

kmer_df = pd.DataFrame(kmer, index=srr_ids)

# =============================================================================
# ALIGN ALL MATRICES
# =============================================================================
print("[5/7] Aligning matrices by common SRR IDs...")

common = (
    set(kmer_df.index)
    & set(amr_df.index)
    & set(pan_df.index)
    & set(meta.index)
)

common = sorted(list(common))

print("Common genomes across all blocks:", len(common))

kmer_df = kmer_df.loc[common]
amr_df = amr_df.loc[common]
pan_df = pan_df.loc[common]
meta = meta.loc[common]

# =============================================================================
# CONCATENATE FEATURES
# =============================================================================
print("[6/7] Concatenating features...")

combined = pd.concat([kmer_df, amr_df, pan_df], axis=1)

combined["Year"] = meta["Year"]
combined["Source"] = meta["Source3"]

print("Final unified shape:", combined.shape)

# =============================================================================
# SAVE
# =============================================================================
print("[7/7] Saving unified feature table...")

combined.to_parquet(OUT_FILE)

print("[DONE] Saved:", OUT_FILE)
