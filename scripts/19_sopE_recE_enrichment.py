#!/usr/bin/env python3

import pandas as pd
import numpy as np
from scipy.stats import fisher_exact
import os

# =========================
# PATHS
# =========================

PANAROO_MATRIX = "/home/samuelajulo/SENBio/Final/Panaroo_Run/results/gene_presence_absence.Rtab"
GENOME_FEATURES = "/home/samuelajulo/SENBio/ML/amr_jepa/features/unified_genome_features.parquet"
CLADE_METADATA = "/home/samuelajulo/SENBio/Final/ITOL/Clade_metadata.txt"

OUTPUT_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa/gene_enrichment"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("[1] Loading gene matrix...")
gene_df = pd.read_csv(PANAROO_MATRIX, sep="\t", index_col=0)
gene_df = gene_df.T
gene_df = gene_df.apply(pd.to_numeric, errors="coerce").fillna(0)

print("[2] Loading metadata...")
features = pd.read_parquet(GENOME_FEATURES)
features["Sample"] = features.index

metadata = pd.read_csv(CLADE_METADATA, sep="\t")
metadata.columns = ["Sample", "Clade"]

df = features.merge(metadata, on="Sample", how="left")
gene_df["Sample"] = gene_df.index
df = df.merge(gene_df, on="Sample", how="left")

# Subset to Clade 3
df = df[df["Clade"] == "Clade 3"]

# Keep Human + Chicken only
df = df[df["Source"].isin(["Human", "Chicken"])]

print("Clade 3 isolates:", len(df))

# =========================
# Define combined SopE presence
# =========================

sop_genes = ["sopE", "sopE2", "sopE_2~~~sopE_1"]
existing_sop = [g for g in sop_genes if g in df.columns]

df["SopE_present"] = 0
if existing_sop:
    df["SopE_present"] = (df[existing_sop].sum(axis=1) > 0).astype(int)

# recE
if "recE" in df.columns:
    df["recE_present"] = df["recE"]
else:
    df["recE_present"] = 0

results = []

for gene_label, col in [("SopE", "SopE_present"), ("recE", "recE_present")]:

    human = df[df["Source"] == "Human"]
    chicken = df[df["Source"] == "Chicken"]

    human_present = human[col].sum()
    human_total = len(human)

    chicken_present = chicken[col].sum()
    chicken_total = len(chicken)

    human_pct = 100 * human_present / human_total if human_total else 0
    chicken_pct = 100 * chicken_present / chicken_total if chicken_total else 0

    table = [
        [human_present, human_total - human_present],
        [chicken_present, chicken_total - chicken_present]
    ]

    odds_ratio, pval = fisher_exact(table)

    results.append({
        "Gene": gene_label,
        "Human_%": round(human_pct, 2),
        "Chicken_%": round(chicken_pct, 2),
        "Odds_Ratio": round(odds_ratio, 3),
        "P_value": pval
    })

results_df = pd.DataFrame(results)

out_path = os.path.join(OUTPUT_DIR, "Clade3_sopE_recE_enrichment_corrected.csv")
results_df.to_csv(out_path, index=False)

print("\nResults:")
print(results_df)
print("\nSaved to:", out_path)
