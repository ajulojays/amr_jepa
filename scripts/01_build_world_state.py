#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

BASE_DIR = "/home/samuelajulo/SENBio"
MASTER_FILE = os.path.join(BASE_DIR, "ML/data_processed/master_training_table.tsv")
OUT_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/data")
os.makedirs(OUT_DIR, exist_ok=True)

print("[1/4] Loading master table...")
df = pd.read_csv(MASTER_FILE, sep="\t", low_memory=False)

print("[2/4] Filtering SE only...")
df = df[df["Serovar"].str.contains("Enteritidis", na=False)].copy()

print("[3/4] Cleaning Source...")
def collapse_source(x):
    if pd.isna(x):
        return "Others"
    x = str(x).lower()
    if "human" in x:
        return "Human"
    if "poultry" in x or "chicken" in x:
        return "Poultry"
    return "Others"

df["Source3"] = df["Clean_Source"].apply(collapse_source)

print("[4/4] Keeping essential columns...")
keep_cols = [
    "Sample",
    "Collection_year",
    "Source3",
    "AMR_gene_count",
    "AMR_symbols",
    "Is_FQR",
    "Has_PMQR",
    "Has_other_AMR",
]
keep_cols = [c for c in keep_cols if c in df.columns]

df = df[keep_cols].dropna(subset=["Collection_year"])
df["Year"] = df["Collection_year"].astype(int)

out_path = os.path.join(OUT_DIR, "se_world_metadata.parquet")
df.to_parquet(out_path, index=False)

print(f"[DONE] Saved: {out_path}")
print(df.head())
