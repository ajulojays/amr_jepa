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
TRANSITION_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/state_transitions.parquet")
MODEL_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/models/minimal_jepa.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CUTOFF_YEAR = 2015

# =============================================================================
# LOAD DATA
# =============================================================================
print("[1/6] Loading data...")
states = pd.read_parquet(STATE_FILE)
transitions = pd.read_parquet(TRANSITION_FILE)

# Filter transitions by cutoff
train_df = transitions[transitions["Year_t"] <= CUTOFF_YEAR]
test_df = transitions[transitions["Year_t"] > CUTOFF_YEAR]

print("Train transitions:", train_df.shape[0])
print("Test transitions:", test_df.shape[0])

X_train = torch.tensor(np.stack(train_df["state_t"].values), dtype=torch.float32).to(DEVICE)
Y_train = torch.tensor(np.stack(train_df["state_t1"].values), dtype=torch.float32).to(DEVICE)

X_test = torch.tensor(np.stack(test_df["state_t"].values), dtype=torch.float32).to(DEVICE)
Y_test = torch.tensor(np.stack(test_df["state_t1"].values), dtype=torch.float32).to(DEVICE)

dim = X_train.shape[1]

# =============================================================================
# MODEL DEFINITION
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
# EVALUATION
# =============================================================================
print("[2/6] Evaluating forecast...")

with torch.no_grad():
    pred_test = model(X_test)
    mse = nn.MSELoss()(pred_test, Y_test).item()

print("Test MSE:", mse)

# Cosine similarity (more interpretable for embeddings)
cos = nn.CosineSimilarity(dim=1)
cos_sim = cos(pred_test, Y_test).mean().item()

print("Mean cosine similarity:", cos_sim)

print("[3/6] Done.")
