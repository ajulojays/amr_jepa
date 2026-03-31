import numpy as np
import os
import matplotlib.pyplot as plt

BASE = "/home/samuelajulo/SENBio/ML/amr_jepa/scenario_outputs"

source = "Chicken"

baseline = np.load(os.path.join(BASE, f"{source}_baseline_rollforward.npy"))
perturb = np.load(os.path.join(BASE, f"{source}_remove_gyrA_D87Y_rollforward.npy"))

mse = ((baseline - perturb) ** 2).mean(axis=1)

plt.plot(range(1, 11), mse)
plt.xlabel("Years into future")
plt.ylabel("MSE from baseline")
plt.title(f"{source} divergence after gyrA removal")
plt.show()

import pandas as pd

states = pd.read_parquet("/home/samuelajulo/SENBio/ML/amr_jepa/features/population_states.parquet")
feature_cols = [c for c in states.columns if c not in ["Year", "Source"]]

gene = "gyrA_D87Y"
idx = feature_cols.index(gene)

baseline = np.load("/home/samuelajulo/SENBio/ML/amr_jepa/scenario_outputs/Chicken_baseline_rollforward.npy")
perturb = np.load("/home/samuelajulo/SENBio/ML/amr_jepa/scenario_outputs/Chicken_remove_gyrA_D87Y_rollforward.npy")

import matplotlib.pyplot as plt

plt.plot(baseline[:, idx], label="Baseline")
plt.plot(perturb[:, idx], label="Removed initial")
plt.legend()
plt.title("gyrA_D87Y trajectory")
plt.show()

recovery_year = np.where(perturb[:, idx] > 0.9 * baseline[:, idx])[0][0]
print("Recovery year:", recovery_year + 1)
