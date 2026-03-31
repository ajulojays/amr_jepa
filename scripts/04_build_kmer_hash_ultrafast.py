#!/usr/bin/env python3
import os
import subprocess
import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# CONFIG
# =============================================================================
ASSEMBLY_DIR = "/home/samuelajulo/SENBio/Final/all_assemblies"
MASTER_FILE = "/home/samuelajulo/SENBio/ML/data_processed/master_training_table.tsv"
CLADE_FILE = "/home/samuelajulo/SENBio/Final/ITOL/Clade_metadata.txt"

OUT_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa/features"
OUT_FILE = os.path.join(OUT_DIR, "kmer512.npy")
TMP_DIR = "/home/samuelajulo/SENBio/ML/amr_jepa/kmc_tmp"

K = 9
DIM = 512
THREADS = 32
MEMORY = 64  # GB

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

# =============================================================================
# LOAD SAMPLES
# =============================================================================
print("[1/6] Loading metadata...")

df = pd.read_csv(MASTER_FILE, sep="\t", low_memory=False)
clade_meta = pd.read_csv(CLADE_FILE, sep="\t")

srr_ids = clade_meta.iloc[:, 0].astype(str).tolist()
df = df[df["Sample"].isin(srr_ids)].copy()
samples = df["Sample"].unique().tolist()

print(f"Total genomes: {len(samples)}")

# =============================================================================
# HASH FUNCTION (FAST INT HASH)
# =============================================================================
def fast_hash(kmer):
    return hash(kmer) & (DIM - 1)  # faster modulo if DIM power of 2

# =============================================================================
# PROCESS ONE GENOME
# =============================================================================
def process_sample(sample):
    fasta = os.path.join(ASSEMBLY_DIR, f"{sample}.fasta")
    db = os.path.join(TMP_DIR, sample)
    dump_file = db + ".txt"

    vec = np.zeros(DIM, dtype=np.float32)

    if not os.path.exists(fasta):
        return vec

    # Run KMC
    subprocess.run([
        "kmc",
        f"-k{K}",
        f"-t{THREADS}",
        f"-m{MEMORY}",
        "-ci1",
        fasta,
        db,
        TMP_DIR
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Dump KMC output
    subprocess.run([
        "kmc_dump",
        db,
        dump_file
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Read kmer dump (VERY SMALL compared to raw sequence)
    try:
        with open(dump_file) as f:
            for line in f:
                kmer, count = line.strip().split()
                idx = fast_hash(kmer)
                vec[idx] += int(count)

        # Normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm

    except:
        pass

    # Clean temp
    for ext in [".kmc_pre", ".kmc_suf", ".txt"]:
        path = db + ext
        if os.path.exists(path):
            os.remove(path)

    return vec

# =============================================================================
# BUILD MATRIX
# =============================================================================
print("[2/6] Building ultra-fast kmer matrix...")

matrix = []
for sample in tqdm(samples):
    matrix.append(process_sample(sample))

matrix = np.vstack(matrix)

print("[3/6] Saving...")
np.save(OUT_FILE, matrix)

print("[DONE]")
print("Shape:", matrix.shape)
