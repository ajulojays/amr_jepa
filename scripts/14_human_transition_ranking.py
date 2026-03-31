#!/usr/bin/env python3
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
STATE_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/population_states.parquet")
MODEL_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/models/minimal_jepa.pt")
RESULT_DIR = os.path.join(BASE_DIR, "ML/amr_jepa/results/human_transition")

os.makedirs(RESULT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START_YEAR = 2015
ROLL_YEARS = 10
SOURCE_START = "Chicken"
TARGET_SOURCE = "Human"

print("Using device:", DEVICE)

# =============================================================================
# LOAD STATES
# =============================================================================
print("[1/6] Loading population states...")
states = pd.read_parquet(STATE_FILE)

feature_cols = [c for c in states.columns if c not in ["Year", "Source"]]

for col in feature_cols:
    states[col] = pd.to_numeric(states[col], errors="coerce")

states[feature_cols] = states[feature_cols].fillna(0).astype(np.float32)

print("Feature dimension:", len(feature_cols))

# =============================================================================
# LOAD MODEL
# =============================================================================
print("[2/6] Loading model...")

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

# =============================================================================
# BASELINE STATES
# =============================================================================
print("[3/6] Preparing baseline trajectories...")

def get_baseline_trajectory(source):
    sub = states[states["Source"] == source].sort_values("Year")
    sub = sub.set_index("Year")

    if START_YEAR not in sub.index:
        raise ValueError(f"Start year missing for {source}")

    current_np = sub.loc[START_YEAR][feature_cols].values.astype(np.float32)
    current_state = torch.tensor(current_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    trajectory = []

    for _ in range(ROLL_YEARS):
        with torch.no_grad():
            current_state = model(current_state)
        trajectory.append(current_state.cpu().numpy().flatten())

    return np.array(trajectory)

baseline_start = get_baseline_trajectory(SOURCE_START)
baseline_target = get_baseline_trajectory(TARGET_SOURCE)

# =============================================================================
# DISTANCE FUNCTION
# =============================================================================
def trajectory_distance(traj1, traj2):
    return np.mean((traj1 - traj2) ** 2)

baseline_distance = trajectory_distance(baseline_start, baseline_target)

print("Baseline Chicken → Human distance:", baseline_distance)

# =============================================================================
# FEATURE PERTURBATION ANALYSIS
# =============================================================================
print("[4/6] Ranking features...")

results = []

start_state = states[
    (states["Source"] == SOURCE_START) &
    (states["Year"] == START_YEAR)
][feature_cols].values.flatten().astype(np.float32)

for idx, feature in tqdm(enumerate(feature_cols), total=len(feature_cols)):

    perturbed = start_state.copy()

    # inject feature (set to 1 if binary, or add small increment)
    if perturbed[idx] == 0:
        perturbed[idx] = 1.0
    else:
        perturbed[idx] *= 1.5

    current_state = torch.tensor(perturbed, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    trajectory = []

    for _ in range(ROLL_YEARS):
        with torch.no_grad():
            current_state = model(current_state)
        trajectory.append(current_state.cpu().numpy().flatten())

    trajectory = np.array(trajectory)

    dist = trajectory_distance(trajectory, baseline_target)

    delta = baseline_distance - dist  # positive means closer to human

    # classify feature type
    if feature.startswith("gyrA_") or feature.startswith(("bla", "tet", "sul", "qnr", "aph", "mds")):
        ftype = "AMR_gene"
    elif feature.startswith("pan_"):
        ftype = "Pan_genome"
    elif feature.startswith("kmer_"):
        ftype = "kmer"
    else:
        ftype = "Other"

    results.append({
        "Feature": feature,
        "Type": ftype,
        "Delta_Human_Convergence": delta,
        "New_Distance": dist
    })

# =============================================================================
# SAVE RESULTS
# =============================================================================
print("[5/6] Saving results...")

df = pd.DataFrame(results)
df = df.sort_values("Delta_Human_Convergence", ascending=False)

csv_path = os.path.join(RESULT_DIR, "human_transition_ranking.csv")
df.to_csv(csv_path, index=False)

print("Saved ranking to:", csv_path)

# =============================================================================
# SUMMARY STATISTICS
# =============================================================================
summary = df.groupby("Type")["Delta_Human_Convergence"].mean().reset_index()

summary_path = os.path.join(RESULT_DIR, "type_contribution_summary.csv")
summary.to_csv(summary_path, index=False)

print("Saved type summary to:", summary_path)

print("[6/6] Done.")
