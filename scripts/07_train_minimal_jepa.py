#!/usr/bin/env python3
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = "/home/samuelajulo/SENBio"
TRANSITION_FILE = os.path.join(BASE_DIR, "ML/amr_jepa/features/state_transitions.parquet")
MODEL_OUT = os.path.join(BASE_DIR, "ML/amr_jepa/models/minimal_jepa.pt")

os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 1000
LR = 1e-3

# =============================================================================
# LOAD TRANSITIONS
# =============================================================================
print("[1/5] Loading transitions...")
df = pd.read_parquet(TRANSITION_FILE)

X = np.stack(df["state_t"].values)
Y = np.stack(df["state_t1"].values)

X = torch.tensor(X, dtype=torch.float32).to(DEVICE)
Y = torch.tensor(Y, dtype=torch.float32).to(DEVICE)

input_dim = X.shape[1]

print("Input dimension:", input_dim)
print("Transitions:", X.shape[0])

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

model = StatePredictor(input_dim).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

# =============================================================================
# TRAIN
# =============================================================================
print("[2/5] Training...")

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    pred = model(X)
    loss = criterion(pred, Y)
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.6f}")

# =============================================================================
# SAVE MODEL
# =============================================================================
print("[3/5] Saving model...")
torch.save(model.state_dict(), MODEL_OUT)

print("[4/5] Final loss:", loss.item())
print("[5/5] Done.")
