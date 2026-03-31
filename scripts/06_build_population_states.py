#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
FEATURE_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/unified_genome_features.parquet")
OUT_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/features")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_STATE_FILE = os.path.join(OUT_DIR, "population_states.parquet")
OUT_TRANSITION_FILE = os.path.join(OUT_DIR, "state_transitions.parquet")

# =============================================================================
# LOAD UNIFIED FEATURES
# =============================================================================
print("[1/6] Loading unified genome features...")
df = pd.read_parquet(FEATURE_FILE)

print("Input shape:", df.shape)

# Separate metadata and features
metadata_cols = ["Year", "Source"]
feature_cols = [c for c in df.columns if c not in metadata_cols]

print("Feature dimension:", len(feature_cols))

# =============================================================================
# BUILD POPULATION STATES
# =============================================================================
print("[2/6] Building Year × Source population states...")

states = (
    df
    .groupby(["Year", "Source"])[feature_cols]
    .mean()
    .reset_index()
)

states = states.sort_values(["Source", "Year"])

print("Number of population states:", states.shape[0])

# =============================================================================
# SAVE STATES
# =============================================================================
print("[3/6] Saving population states...")
states.to_parquet(OUT_STATE_FILE)

# =============================================================================
# BUILD TEMPORAL TRANSITIONS
# =============================================================================
print("[4/6] Building state transitions...")

transitions = []

for source in states["Source"].unique():
    sub = states[states["Source"] == source].sort_values("Year")
    
    for i in range(len(sub) - 1):
        t0 = sub.iloc[i]
        t1 = sub.iloc[i + 1]
        
        transitions.append({
            "Source": source,
            "Year_t": int(t0["Year"]),
            "Year_t1": int(t1["Year"]),
            "state_t": t0[feature_cols].values.astype(np.float32),
            "state_t1": t1[feature_cols].values.astype(np.float32)
        })

transitions_df = pd.DataFrame(transitions)

print("Number of transitions:", transitions_df.shape[0])

# =============================================================================
# SAVE TRANSITIONS
# =============================================================================
print("[5/6] Saving transitions...")
transitions_df.to_parquet(OUT_TRANSITION_FILE)

print("[6/6] Done.")
print("States shape:", states.shape)
print("Transitions shape:", transitions_df.shape)
