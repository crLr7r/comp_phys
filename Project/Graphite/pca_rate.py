import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PATH = Path("energy_data/joint_null")

df = pd.read_csv(
    PATH / "state_null_pca_scores.csv"
)

fig, axes = plt.subplots(
    3, 1, figsize=(10, 10), sharex=True
)

results = []

for subject, g in df.groupby("subject"):

    g = g.sort_values("relative_year")

    t = g["relative_year"].to_numpy()
    pc = g[["PC1", "PC2"]].to_numpy()

    dt = np.diff(t)
    velocity = np.diff(pc, axis=0) / dt[:, None]

    speed = np.linalg.norm(velocity, axis=1)

    axes[0].plot(
        t[1:], velocity[:, 0], "o-", label=subject
    )

    axes[1].plot(
        t[1:], velocity[:, 1], "o-", label=subject
    )

    axes[2].plot(
        t[1:], speed, "o-", label=subject
    )

    results.append(pd.DataFrame({
        "subject": subject,
        "relative_year": t[1:],
        "PC1_rate": velocity[:, 0],
        "PC2_rate": velocity[:, 1],
        "PC_speed": speed
    }))

axes[0].set_ylabel("PC1 rate")
axes[1].set_ylabel("PC2 rate")
axes[2].set_ylabel("Trajectory speed")

for ax in axes:
    ax.axvline(0, color="red", ls="--")
    ax.axhline(0, color="gray", ls="--")
    ax.grid(alpha=0.2)

axes[0].legend()
axes[-1].set_xlabel("Years relative to event")

plt.tight_layout()
plt.savefig(PATH / "state_pca_rate.png", dpi=300)

pd.concat(results, ignore_index=True).to_csv(
    PATH / "state_pca_rate.csv", index=False
)

plt.show()