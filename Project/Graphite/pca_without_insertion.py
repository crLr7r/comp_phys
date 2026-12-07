import pandas as pd
import matplotlib.pyplot as plt
import pca_null as pn

STATE = [
    "border",
    "novelty",
    "onsite_relative",
    "coupling_structure",
    "mixing_entropy"
]

EVOLUTION = [
    "border_rate",
    "novelty_rate",
    "onsite_velocity",
    "coupling_velocity",
    "mixing_entropy"
]

def main():

    state = pd.read_csv(
        pn.OUT / "state_null_pca_diagnostics.csv"
    )

    evolution = pd.read_csv(
        pn.OUT / "evolution_null_pca_diagnostics.csv"
    )

    pn.plot_pca(
        state, STATE,
        "state_pca"
    )

    pn.plot_pca(
        evolution, EVOLUTION,
        "evolution_pca"
    )

    plt.show()


if __name__ == "__main__":
    main()