import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

def draw_network(G, communities):
    node_count = nx.get_node_attributes(G, 'count')
    if not node_count:
        node_count = dict(G.degree(weight="weight"))

    node_color = {}

    for i, community in enumerate(communities):
        for node in community:
            node_color[node] = i

    pos = nx.spring_layout(
        G,
        k=1.5,
        iterations=200,
        seed=42
    )

    plt.figure(figsize=(15, 12))

    nx.draw_networkx(
        G,
        pos=pos,
        node_color=[node_color[n] for n in G.nodes],
        cmap=plt.cm.tab20,
        node_size=[node_count[n] * 50 for n in G.nodes],
        width=[G[a][b]["weight"] * 0.7 for a, b in G.edges],
        font_size=5,
        alpha=0.8
    )

    plt.axis("off")
    plt.show()

def draw_aggregated_network(H):

    # 시각화할 때만 self-loop 제거
    G = H.copy()
    G.remove_edges_from(list(nx.selfloop_edges(G)))

    # Isolated node 제거
    #G.remove_nodes_from(list(nx.isolates(G)))

    # #가장 큼 connected component만 그리기
    # largest = max(nx.connected_components(G), key=len)
    # G = G.subgraph(largest).copy()

    pos = nx.spring_layout(
        G,
        k=2.0,
        iterations=300,
        weight=None,    # 그림상에서 weight는 무시
        seed=42
    )

    max_weight = max(
        (d["weight"] for _, _, d in G.edges(data=True)),
        default=1
    ) or 1

    width = [
        G[a][b]["weight"] / max_weight * 5
        for a, b in G.edges
    ]

    node_size = [
        np.sqrt(G.nodes[n]["size"]) * 100
        for n in G.nodes
    ]

    nx.draw_networkx(
        G,
        pos=pos,
        labels=nx.get_node_attributes(G, "label"),
        node_size=node_size,
        width=width,
        node_color=list(range(G.number_of_nodes())),
        cmap=plt.cm.tab20,
        font_size=8,
        alpha=0.8
    )

    plt.axis("off")
    plt.show()

def draw_consensus_matrix(P, T):
    # 동시 관측 횟수가 너무 적은 경우 제외
    display = np.where(T >= 50, P, np.nan)

    cmap = plt.cm.Blues.copy()
    cmap.set_bad("lightgray")

    plt.imshow(display, cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(label="Consensus probability")
    plt.xlabel("Keyword index")
    plt.ylabel("Keyword index")
    plt.title("Consensus matrix (1990-1992)")
    plt.show()

def draw_consensus_probablity(P, T, plot=True):
    # 대각 성분과 중복되는 하삼각 성분 제외
    mask = np.triu(np.ones(P.shape, dtype=bool), k=1)
    mask &= (T >= 50)
    if plot:
        plt.hist(P[mask], bins=50, range=(0, 1))
        plt.xlabel("Consensus probability")
        plt.ylabel("Number of keyword pairs")
        plt.show()

def draw_energy_trend(summary):

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9), sharex=True
    )

    columns = ["border", "novelty", "insertion"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    for ax, col, color in zip(axes, columns, colors):

        ax.plot(
            summary["year"],
            summary[col],
            marker="o",
            color=color
        )

        ax.axvline(
            2004, color="red",
            linestyle="--", alpha=0.6
        )

        ax.set_ylabel(f"{col.capitalize()} energy")
        ax.grid(alpha=0.2)

    axes[1].axhline(
        0, color="gray", linestyle="--"
    )

    axes[-1].set_xlabel("Year")
    axes[-1].set_xticks(summary["year"])

    plt.tight_layout()
    plt.savefig(f"energy_trend.png")
    plt.show()


def draw_energy_null(summary, col):

    t = summary["year"]

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True
    )

    axes[0].plot(
        t, summary[col],
        "o-", label="Observed"
    )

    axes[0].plot(
        t, summary[f"{col}_null"],
        "--", label="Null model"
    )

    axes[0].fill_between(
        t,
        summary[f"{col}_null_lower"],
        summary[f"{col}_null_upper"],
        alpha=0.2,
        label="95% null interval"
    )

    axes[0].set_ylabel(f"{col.capitalize()} energy")
    axes[0].legend()

    axes[1].plot(
        t, summary[f"{col}_excess"],
        "o-", color="tab:green"
    )

    axes[1].axhline(
        0, color="gray", linestyle="--"
    )

    axes[1].set_ylabel("Excess energy")
    axes[1].set_xlabel("Year")

    for ax in axes:
        ax.axvline(
            2004, color="red",
            linestyle="--", alpha=0.6
        )
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

def draw_energy_fluctuation(summary):

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9), sharex=True
    )

    t = summary["year"]

    columns = ["border", "novelty", "insertion"]

    for ax, col in zip(axes, columns):

        mean = summary[f"{col}_mean"]
        std = summary[f"{col}_std"]

        ax.plot(
            t, summary[col],
            "o-", label="Full sample"
        )

        ax.plot(
            t, mean,
            "--", label="Split-sample mean"
        )

        ax.fill_between(
            t,
            mean - std,
            mean + std,
            alpha=0.2,
            label="Split-sample ±1 SD"
        )

        ax.axvline(
            2004, color="red",
            linestyle="--", alpha=0.6
        )

        ax.set_ylabel(f"{col.capitalize()} energy")
        ax.legend()
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Year")

    plt.tight_layout()
    plt.show()

def draw_relative_perturbation(H0, hamiltonians):

    years = [np.mean(p) for p in hamiltonians]

    D0 = np.diag(np.diag(H0))
    O0 = H0 - D0

    norm_D0 = np.linalg.norm(D0)
    norm_O0 = np.linalg.norm(O0)

    P_site = []
    P_hop = []

    for d in hamiltonians.values():

        delta = d["delta_H"]

        D = np.diag(np.diag(delta))
        O = delta - D

        P_site.append(np.linalg.norm(D) / norm_D0)
        P_hop.append(np.linalg.norm(O) / norm_O0)

    plt.figure(figsize=(10, 5))

    plt.plot(years, P_site, "o-", label="On-site")
    plt.plot(years, P_hop, "o-", label="Hopping")

    plt.axvline(2004, color="red", linestyle="--")

    plt.xlabel("Year")
    plt.ylabel("Relative perturbation strength")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()