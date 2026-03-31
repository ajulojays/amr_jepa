#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
STATE_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/population_states.parquet")
SCENARIO_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/scenario_outputs")
RESULT_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/results/fqr_attractor_plots")

os.makedirs(RESULT_DIR, exist_ok=True)

SOURCE = "Chicken"   # change if needed
ROLL_YEARS = 10

# =============================================================================
# LOAD STATE METADATA
# =============================================================================
states = pd.read_parquet(STATE_FILE)
feature_cols = [c for c in states.columns if c not in ["Year", "Source"]]

# =============================================================================
# Identify FQR features automatically
# =============================================================================
fqr_features = [f for f in feature_cols if f.startswith("gyrA_")]

print("FQR features detected:")
print(fqr_features)

# =============================================================================
# LOAD BASELINE
# =============================================================================
baseline = np.load(
    os.path.join(SCENARIO_DIR, f"{SOURCE}_baseline_rollforward.npy")
)

# =============================================================================
# LOOP THROUGH ALL FQR FEATURES
# =============================================================================
for gene in fqr_features:

    print(f"Processing {gene}...")

    pert_file = os.path.join(
        SCENARIO_DIR,
        f"{SOURCE}_remove_{gene}_rollforward.npy"
    )

    if not os.path.exists(pert_file):
        print(f"Missing perturbation file for {gene}, skipping.")
        continue

    perturb = np.load(pert_file)

    idx = feature_cols.index(gene)

    plt.figure()
    plt.plot(baseline[:, idx], label="Baseline")
    plt.plot(perturb[:, idx], label="Removed initial")
    plt.xlabel("Years into future")
    plt.ylabel("Feature value")
    plt.title(f"{gene} trajectory ({SOURCE})")
    plt.legend()

    out_path = os.path.join(
        RESULT_DIR,
        f"{SOURCE}_{gene}_trajectory.png"
    )

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot: {out_path}")

print("Done.")
