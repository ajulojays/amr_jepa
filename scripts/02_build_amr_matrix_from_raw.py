#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
import re

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
AMR_FILE = os.path.join(BASE_DIR, "Final/AMRFinderplus/master_AMRFinder_report.tsv")
CLADE_FILE = os.path.join(BASE_DIR, "Final/ITOL/Clade_metadata.txt")

OUT_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/features")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_FILE = os.path.join(OUT_DIR, "amr_binary_matrix.parquet")

# =============================================================================
# HELPER: Normalize Sample IDs
# =============================================================================
def normalize_sample_id(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    s = os.path.basename(s)
    s = re.sub(r"\.(fasta|fa|fna|tsv|txt)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(_trimmed.*)$", "", s)
    s = re.sub(r"(_pure.*)$", "", s)
    m = re.search(r"(SRR\d+)", s)
    return m.group(1) if m else None

# =============================================================================
# LOAD CLADE METADATA
# =============================================================================
print("[1/6] Loading clade metadata...")
clade_meta = pd.read_csv(CLADE_FILE, sep="\t")

raw_ids = clade_meta.iloc[:, 0].astype(str)

# Keep only SRR IDs
clade_samples = sorted([
    x for x in raw_ids
    if re.match(r"^SRR\d+$", x)
])

print(f"Total SRR genomes in clade metadata: {len(clade_samples)}")

# =============================================================================
# LOAD AMRFINDERPLUS REPORT
# =============================================================================
print("[2/6] Loading AMRFinderPlus report...")
amr = pd.read_csv(AMR_FILE, sep="\t", low_memory=False)

print(f"Total raw records: {amr.shape[0]}")

# Keep only true AMR
amr = amr[amr["Type"].str.upper() == "AMR"].copy()

print(f"AMR-only records: {amr.shape[0]}")

# Normalize sample IDs
sample_col = "Sample" if "Sample" in amr.columns else "sample"
amr["Sample"] = amr[sample_col].map(normalize_sample_id)

# Keep only SRR genomes
amr = amr[amr["Sample"].isin(clade_samples)].copy()

print(f"AMR records after SRR filtering: {amr.shape[0]}")

# =============================================================================
# BUILD BINARY MATRIX
# =============================================================================
print("[3/6] Building AMR binary matrix...")

amr["Gene"] = amr["Element symbol"].astype(str).str.strip()

binary = (
    amr.assign(value=1)
       .pivot_table(index="Sample", columns="Gene", values="value", fill_value=0)
       .astype(np.int8)
)

print(f"Initial AMR matrix shape: {binary.shape}")

# =============================================================================
# REMOVE ULTRA-RARE GENES (<1%)
# =============================================================================
print("[4/6] Removing ultra-rare genes (<1% prevalence)...")

min_count = max(2, int(0.01 * len(clade_samples)))
gene_counts = binary.sum(axis=0)
binary = binary.loc[:, gene_counts >= min_count]

print(f"Filtered AMR matrix shape: {binary.shape}")

# =============================================================================
# REINDEX TO FULL SRR GENOME LIST
# =============================================================================
print("[5/6] Reindexing to full SRR genome universe...")

binary = (
    binary
    .reindex(clade_samples)
    .fillna(0)
    .astype(np.int8)
)

print(f"Final AMR matrix shape (all SRR genomes): {binary.shape}")

# =============================================================================
# SAVE
# =============================================================================
print("[6/6] Saving...")
binary.to_parquet(OUT_FILE)

print("[DONE]")
print(f"Saved to: {OUT_FILE}")
print(binary.head())
