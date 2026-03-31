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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START_YEAR = 2009
END_YEAR = 2020

# =============================================================================
# LOAD STATES
# =============================================================================
print("[1/6] Loading states...")
states = pd.read_parquet(STATE_FILE)

feature_cols = [c for c in states.columns if c not in ["Year", "Source"]]

# 🔥 FORCE NUMERIC
for col in feature_cols:
    states[col] = pd.to_numeric(states[col], errors="coerce")

states[feature_cols] = states[feature_cols].fillna(0).astype(np.float32)

# =============================================================================
# MODEL
# =============================================================================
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

cos = nn.CosineSimilarity(dim=1)

print("[2/6] Rolling forward...")

# =============================================================================
# ROLL FORWARD
# =============================================================================
for source in sorted(states["Source"].unique()):
    print(f"\n=== Source: {source} ===")
    
    sub = states[states["Source"] == source].sort_values("Year")
    sub = sub.set_index("Year")

    if START_YEAR not in sub.index:
        print("Start year missing, skipping.")
        continue

    current_np = sub.loc[START_YEAR][feature_cols].values.astype(np.float32)
    current_state = torch.from_numpy(current_np).unsqueeze(0).to(DEVICE)

    for future_year in range(START_YEAR + 1, END_YEAR + 1):

        with torch.no_grad():
            current_state = model(current_state)

        if future_year not in sub.index:
            continue

        real_np = sub.loc[future_year][feature_cols].values.astype(np.float32)
        real_state = torch.from_numpy(real_np).unsqueeze(0).to(DEVICE)

        mse = nn.MSELoss()(current_state, real_state).item()
        cosine = cos(current_state, real_state).item()

        print(f"{future_year} | MSE: {mse:.6f} | Cosine: {cosine:.4f}")

print("\n[3/6] Done.")
