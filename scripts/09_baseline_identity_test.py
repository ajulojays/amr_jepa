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
TRANSITION_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/state_transitions.parquet")
MODEL_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/models/minimal_jepa.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CUTOFF_YEAR = 2015

# =============================================================================
# LOAD TRANSITIONS
# =============================================================================
print("[1/5] Loading transitions...")
df = pd.read_parquet(TRANSITION_FILE)

train_df = df[df["Year_t"] <= CUTOFF_YEAR]
test_df = df[df["Year_t"] > CUTOFF_YEAR]

X_test = torch.tensor(np.stack(test_df["state_t"].values), dtype=torch.float32).to(DEVICE)
Y_test = torch.tensor(np.stack(test_df["state_t1"].values), dtype=torch.float32).to(DEVICE)

dim = X_test.shape[1]

# =============================================================================
# LOAD TRAINED MODEL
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

model = StatePredictor(dim).to(DEVICE)
model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
model.eval()

# =============================================================================
# EVALUATE JEPA
# =============================================================================
print("[2/5] Evaluating JEPA...")

with torch.no_grad():
    pred_jepa = model(X_test)
    mse_jepa = nn.MSELoss()(pred_jepa, Y_test).item()
    cos = nn.CosineSimilarity(dim=1)
    cos_jepa = cos(pred_jepa, Y_test).mean().item()

print("JEPA MSE:", mse_jepa)
print("JEPA cosine:", cos_jepa)

# =============================================================================
# EVALUATE BASELINE (IDENTITY)
# =============================================================================
print("[3/5] Evaluating identity baseline...")

baseline_pred = X_test  # s_{t+1} = s_t

mse_base = nn.MSELoss()(baseline_pred, Y_test).item()
cos_base = cos(baseline_pred, Y_test).mean().item()

print("Baseline MSE:", mse_base)
print("Baseline cosine:", cos_base)

# =============================================================================
# COMPARISON
# =============================================================================
print("[4/5] Comparison summary")

improvement = mse_base - mse_jepa
print("MSE improvement over baseline:", improvement)

print("[5/5] Done.")
