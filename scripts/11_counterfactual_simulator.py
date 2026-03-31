#!/usr/bin/env python3
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
STATE_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/population_states.parquet")
MODEL_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/models/minimal_jepa.pt")
OUT_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/scenario_outputs")

os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START_YEAR = 2015
ROLL_YEARS = 10

print(f"Using device: {DEVICE}")

# =============================================================================
# LOAD STATES
# =============================================================================
print("[1/6] Loading population states...")
states = pd.read_parquet(STATE_FILE)

feature_cols = [c for c in states.columns if c not in ["Year", "Source"]]

# Force numeric
for col in feature_cols:
    states[col] = pd.to_numeric(states[col], errors="coerce")

states[feature_cols] = states[feature_cols].fillna(0).astype(np.float32)

print("Feature dimension:", len(feature_cols))

# =============================================================================
# LOAD MODEL
# =============================================================================
print("[2/6] Loading JEPA model...")

class StatePredictor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 512),
            nn.ReLU(),
            nn.Linear(512, dim)
        )

    def forward(self, x):
        return self.net(x)

dim = len(feature_cols)
model = StatePredictor(dim).to(DEVICE)
model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
model.eval()

print("Model loaded.")

# =============================================================================
# PERTURBATION FUNCTIONS
# =============================================================================
def remove_gene(state_np, gene_name):
    state_np = state_np.copy()
    if gene_name in feature_cols:
        idx = feature_cols.index(gene_name)
        state_np[idx] = 0.0
    return state_np

def global_amr_reduction(state_np, reduction_factor=0.5):
    state_np = state_np.copy()
    for gene in feature_cols:
        if gene.startswith(("gyrA_", "bla", "tet", "sul", "qnr", "aph", "mds")):
            idx = feature_cols.index(gene)
            state_np[idx] *= reduction_factor
    return state_np

# =============================================================================
# SIMULATION FUNCTION
# =============================================================================
def simulate_scenario(source, scenario_name, perturbation_fn=None):

    print(f"\nSimulating: {source} | {scenario_name}")

    sub = states[states["Source"] == source].sort_values("Year")
    sub = sub.set_index("Year")

    if START_YEAR not in sub.index:
        print("Start year missing, skipping.")
        return

    current_np = sub.loc[START_YEAR][feature_cols].values.astype(np.float32)

    if perturbation_fn is not None:
        current_np = perturbation_fn(current_np)

    current_state = torch.tensor(current_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    trajectory = []

    for step in range(1, ROLL_YEARS + 1):
        with torch.no_grad():
            current_state = model(current_state)

        trajectory.append(current_state.cpu().numpy().flatten())

    trajectory = np.array(trajectory)

    out_file = os.path.join(
        OUT_DIR,
        f"{source}_{scenario_name}_rollforward.npy"
    )

    np.save(out_file, trajectory)

    print(f"Saved: {out_file}")

# =============================================================================
# IDENTIFY FQR FEATURES
# =============================================================================
print("[3/6] Identifying FQR mutations...")
fqr_features = [f for f in feature_cols if f.startswith("gyrA_")]
print("Detected FQR features:")
print(fqr_features)

# =============================================================================
# RUN SCENARIOS
# =============================================================================
print("[4/6] Running simulations...")

for source in states["Source"].unique():

    # Baseline
    simulate_scenario(source, "baseline")

    # Remove each FQR mutation individually
    for gene in fqr_features:
        simulate_scenario(
            source,
            f"remove_{gene}",
            perturbation_fn=lambda x, g=gene: remove_gene(x, g)
        )

    # Global AMR reduction
    simulate_scenario(
        source,
        "global_AMR_reduction",
        perturbation_fn=lambda x: global_amr_reduction(x, 0.5)
    )

print("\n[5/6] All simulations complete.")
print("[6/6] Done.")
