import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PATH = Path("energy_data/joint_null")

MODELS = [
    "state_no_insertion_pca",
    "evolution_no_insertion_pca"
]

fig, axes = plt.subplots(
    2, 1, figsize=(10, 7), sharex=True
)

for ax, model in zip(axes, MODELS):

    df = pd.read_csv(PATH / f"{model}_scores.csv")

    results = []

    for t, g in df.groupby("relative_year"):

        if g["subject"].nunique() != df["subject"].nunique():
            continue

        # 전체 5차원 PC 공간
        Z = g[["PC1", "PC2", "PC3", "PC4", "PC5"]].to_numpy()

        center = Z.mean(axis=0)

        dispersion = np.sqrt(
            np.mean(np.sum((Z - center)**2, axis=1))
        )

        results.append([t, dispersion])

    result = pd.DataFrame(
        results, columns=["relative_year", "dispersion"]
    ).sort_values("relative_year")

    ax.plot(
        result["relative_year"],
        result["dispersion"],
        "o-"
    )

    ax.axvline(0, color="red", ls="--")
    ax.set_title(model)
    ax.set_ylabel("State dispersion")
    ax.grid(alpha=0.25)

    result.to_csv(
        PATH / f"{model}_convergence.csv",
        index=False
    )

axes[-1].set_xlabel("Years relative to event")

plt.tight_layout()
plt.savefig(PATH / "convergence.png", dpi=300)
plt.show()