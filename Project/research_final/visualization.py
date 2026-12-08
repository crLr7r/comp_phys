import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

EVENT = 2004
SUBJECT = 'graphite'

# Ai에게 요구: keyword graph에서 community별 색상, 출현 빈도별 node 크기, weight별 edge 두께를 표시하는 함수를 작성해달라고 함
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

# Ai에게 요구: community를 node로 표현한 aggregated graph를 self-loop 없이 시각화하는 함수를 작성해달라고 함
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

# Ai에게 요구: consensus graph의 가장 큰 연결 성분을 선택할 수 있게 하고 community 색상과 중심 keyword를 표시하는 함수를 작성해달라고 함
def draw_consensus_network(
    G,
    communities,
    title=None,
    largest_component=True,
    top_labels_per_community=3,
    seed=42
):
    """
    Consensus network 시각화
    - G: consensus graph
    - communities: Louvain 등으로 얻은 community list
    - largest_component=True 이면 가장 큰 connected component만 그림
    - 각 community에서 weighted degree가 큰 keyword 몇 개만 label 표시
    """

    G = G.copy()

    if largest_component and G.number_of_nodes() > 0:
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()

        communities = [
            set(c) & set(G.nodes)
            for c in communities
        ]
        #communities = [c for c in communities if len(c) > 0]

    weighted_degree = dict(G.degree(weight="weight"))

    membership = {}
    for i, community in enumerate(communities):
        for node in community:
            membership[node] = i

    node_colors = [membership.get(n, -1) for n in G.nodes]

    # 노드 크기: weighted degree 기반
    max_degree = max(weighted_degree.values(), default=1) or 1

    node_sizes = [
        30 + 350 * weighted_degree[n] / max_degree
        for n in G.nodes
    ]

    # edge width 정규화
    edge_weights = [d["weight"] for _, _, d in G.edges(data=True)]
    if edge_weights:
        max_w = max(edge_weights)
        widths = [0.5 + 4 * (w / max_w) for w in edge_weights]
    else:
        widths = []

    # label은 각 community에서 중심적인 keyword 몇 개만
    labels = {}
    for community in communities:
        ranked = sorted(
            community,
            key=lambda n: weighted_degree.get(n, 0),
            reverse=True
        )
        for node in ranked[:top_labels_per_community]:
            labels[node] = node

    pos = nx.spring_layout(
        G,
        weight="weight",
        k=1.5 / np.sqrt(max(G.number_of_nodes(), 1)),
        iterations=300,
        seed=seed
    )

    plt.figure(figsize=(14, 11))

    nx.draw_networkx_edges(
        G, pos,
        width=widths,
        alpha=0.25
    )

    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        cmap=plt.cm.tab20,
        node_size=node_sizes,
        alpha=0.9
    )

    nx.draw_networkx_labels(
        G, pos,
        labels=labels,
        font_size=8
    )

    if title is not None:
        plt.title(title)

    plt.axis("off")
    plt.tight_layout()
    plt.show()

# Ai에게 요구: 관측 횟수가 부족한 원소를 제외하고 consensus probability matrix를 heatmap으로 표현하는 함수를 작성해달라고 함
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

# Ai에게 요구: 대각 및 중복 원소와 관측 횟수가 부족한 pair를 제외한 consensus probability histogram을 그리는 함수를 작성해달라고 함
def draw_consensus_probablity(P, T, plot=True):
    # 대각 성분과 중복되는 하삼각 성분 제외
    mask = np.triu(np.ones(P.shape, dtype=bool), k=1)
    mask &= (T >= 50)
    if plot:
        plt.hist(P[mask], bins=50, range=(0, 1))
        plt.xlabel("Consensus probability")
        plt.ylabel("Number of keyword pairs")
        plt.show()

# Ai에게 요구: border와 novelty energy의 연도별 추이와 breakthrough 시점을 표시하는 함수를 작성해달라고 함
def draw_energy_trend(summary):

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True
    )

    columns = ["border", "novelty"]
    colors = ["tab:blue", "tab:orange"]

    for ax, col, color in zip(axes, columns, colors):

        ax.plot(
            summary["year"],
            summary[col],
            marker="o",
            color=color
        )

        ax.axvline(
            EVENT, color="red",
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
    plt.savefig(f"{SUBJECT}_energy_trend.png")
    plt.show()


# Ai에게 요구: 관측 energy와 null 평균 및 중앙 95% 범위, excess energy의 시간 변화를 비교하는 함수를 작성해달라고 함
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
            EVENT, color="red",
            linestyle="--", alpha=0.6
        )
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

# Ai에게 요구: 전체 표본 energy와 split-sample 평균 및 1 표준편차 범위를 비교하는 함수를 작성해달라고 함
def draw_energy_fluctuation(summary):

    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True
    )

    t = summary["year"]

    columns = ["border", "novelty"]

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
            EVENT, color="red",
            linestyle="--", alpha=0.6
        )

        ax.set_ylabel(f"{col.capitalize()} energy")
        ax.legend()
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Year")

    plt.tight_layout()
    plt.show()

# Ai에게 요구: Hamiltonian의 diagonal과 off-diagonal 변화량을 각각 reference norm으로 나누어 비교하는 함수를 작성해달라고 함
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

    plt.axvline(EVENT, color="red", linestyle="--")

    plt.xlabel("Year")
    plt.ylabel("Relative perturbation strength")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


# Ai에게 요구: coupling을 평균 scale과 상대적인 structure로 분해하여 각각의 reference 대비 변화를 그리는 함수를 작성해달라고 함
def draw_coupling_decomposition(J0, hamiltonians):

    years = [np.mean(p) for p in hamiltonians]
    mask = ~np.eye(len(J0), dtype=bool)

    scale0 = J0[mask].mean()
    R0 = J0 / scale0

    P_scale = []
    P_structure = []

    for d in hamiltonians.values():

        J = d["J"]

        scale = J[mask].mean()
        R = J / scale

        P_scale.append(scale / scale0 - 1)

        P_structure.append(
            np.linalg.norm(R - R0)
            / np.linalg.norm(R0)
        )

    plt.figure(figsize=(10, 5))

    plt.plot(years, P_scale, "o-",
             label="Coupling scale")

    plt.plot(years, P_structure, "o-",
             label="Coupling structure")

    plt.axvline(EVENT, color="red", linestyle="--")
    plt.axhline(0, color="gray", linestyle="--")

    plt.xlabel("Year")
    plt.ylabel("Relative change")
    plt.legend()
    plt.tight_layout()
    plt.show()

# Ai에게 요구: 평균 coupling으로 정규화한 뒤 각 community pair의 reference 대비 연결 강도 변화를 heatmap으로 그리는 함수를 작성해달라고 함
def draw_coupling_structure(J0, hamiltonians):

    years = [np.mean(p) for p in hamiltonians]
    n = len(J0)

    mask = ~np.eye(n, dtype=bool)

    R0 = J0 / J0[mask].mean()

    pairs = [(i, j) for i in range(n)
             for j in range(i + 1, n)]

    changes = []

    for d in hamiltonians.values():

        J = d["J"]
        R = J / J[mask].mean()

        changes.append([
            R[i, j] - R0[i, j]
            for i, j in pairs
        ])

    changes = np.array(changes).T
    vmax = np.max(np.abs(changes))

    plt.figure(figsize=(12, 8))

    plt.imshow(
        changes,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    plt.xticks(range(len(years)), years, rotation=45)
    plt.yticks(
        range(len(pairs)),
        [f"{i}-{j}" for i, j in pairs]
    )

    plt.axvline(
        np.interp(EVENT, years, np.arange(len(years))),
        color="black", linestyle="--"
    )

    plt.colorbar(label="Coupling structure change")
    plt.xlabel("Year")
    plt.ylabel("Community pair")
    plt.tight_layout()
    plt.show()

# Ai에게 요구: Hamiltonian의 eigenenergy, 최저 spectral gap 및 전체 bandwidth의 시간 변화를 그리는 함수를 작성해달라고 함
def draw_eigenspectrum(H0, hamiltonians):

    years = np.array([np.mean(p) for p in hamiltonians])

    E0 = np.linalg.eigvalsh(H0)

    E = np.array([
        d["eigenvalues"]
        for d in hamiltonians.values()
    ])

    fig, axes = plt.subplots(3, 1, figsize=(10, 12),
                             sharex=True)

    # 1. Eigenspectrum
    for n in range(len(E0)):
        axes[0].plot(years, E[:, n], "o-", label=f"E{n}")

    axes[0].set_ylabel("Eigenenergy")
    axes[0].legend(ncol=4)

    # 2. Lowest spectral gap
    gap = E[:, 1] - E[:, 0]
    gap0 = E0[1] - E0[0]

    axes[1].plot(years, gap, "o-")
    axes[1].axhline(gap0, color="gray", linestyle="--")
    axes[1].set_ylabel("Spectral gap")

    # 3. Spectral bandwidth
    width = E[:, -1] - E[:, 0]
    width0 = E0[-1] - E0[0]

    axes[2].plot(years, width, "o-")
    axes[2].axhline(width0, color="gray", linestyle="--")
    axes[2].set_ylabel("Spectral bandwidth")

    for ax in axes:
        ax.axvline(EVENT, color="red", linestyle="--")
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Year")

    plt.tight_layout()
    plt.show()

# Ai에게 요구: 최저 eigenenergy를 제외한 spectrum, 인접 gap 및 bandwidth의 변화를 그리는 함수를 작성해달라고 함
def draw_reduced_eigenspectrum(H0, hamiltonians):

    years = np.array([np.mean(p) for p in hamiltonians])

    E0 = np.linalg.eigvalsh(H0)[1:]

    E = np.array([
        d["eigenvalues"][1:]
        for d in hamiltonians.values()
    ])

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 12), sharex=True
    )

    # 1. Eigenspectrum excluding ground state
    for n in range(E.shape[1]):
        axes[0].plot(
            years, E[:, n], "o-", label=f"E{n+1}"
        )

    axes[0].set_ylabel("Eigenenergy")
    axes[0].legend(ncol=3)

    # 2. Adjacent spectral gaps
    gaps = np.diff(E, axis=1)

    for n in range(gaps.shape[1]):
        axes[1].plot(
            years, gaps[:, n], "o-",
            label=f"E{n+2}-E{n+1}"
        )

    axes[1].set_ylabel("Adjacent spectral gap")
    axes[1].legend(ncol=3)

    # 3. Reduced spectral bandwidth
    width = E[:, -1] - E[:, 0]
    width0 = E0[-1] - E0[0]

    axes[2].plot(years, width, "o-")
    axes[2].axhline(
        width0, color="gray", linestyle="--"
    )
    axes[2].set_ylabel("Reduced spectral bandwidth")

    for ax in axes:
        ax.axvline(EVENT, color="red", linestyle="--")
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Year")

    plt.tight_layout()
    plt.show()

    # weights = np.array([
    #     np.abs(d["eigenvectors"]) ** 2
    #     for d in hamiltonians.values()
    # ])
    #
    # for weight in weights: print(weight[3])

# Ai에게 요구: 특정 eigenstate와 다음 시점의 모든 eigenstate 사이의 squared overlap을 heatmap으로 나타내는 함수를 작성해달라고 함
def draw_eigenstate_overlap(hamiltonians, n=3):

    years = np.array([np.mean(p) for p in hamiltonians])

    U = np.array([
        d["eigenvectors"]
        for d in hamiltonians.values()
    ])

    overlap = np.array([
        np.abs(U[i][:, n].conj() @ U[i+1])**2
        for i in range(len(U)-1)
    ])

    plt.figure(figsize=(12, 5))

    plt.imshow(
        overlap.T,
        aspect="auto",
        cmap="viridis",
        vmin=0, vmax=1
    )

    plt.xticks(
        range(len(years)-1),
        [f"{a:g} → {b:g}"
         for a, b in zip(years[:-1], years[1:])],
        rotation=45
    )

    plt.yticks(
        range(U.shape[2]),
        [f"E{i}" for i in range(U.shape[2])]
    )

    plt.colorbar(label="Squared overlap")
    plt.title(f"Temporal overlap of eigenstate {n}")
    plt.tight_layout()
    plt.show()

# Ai에게 요구: 인접 시점 eigenbasis의 squared overlap으로 평균 정규화 Shannon entropy를 계산해 시간에 따라 그리는 함수를 작성해달라고 함
def draw_eigenstate_mixing(hamiltonians):

    periods = sorted(hamiltonians)
    years = np.array([np.mean(p) for p in periods])

    U = np.array([
        hamiltonians[p]["eigenvectors"]
        for p in periods
    ])

    K = U.shape[2]

    F = np.array([
        np.abs(U[i].conj().T @ U[i+1])**2
        for i in range(len(U)-1)
    ])

    entropy = -np.sum(
        F * np.log(np.clip(F, 1e-15, 1)),
        axis=2
    ) / np.log(K)

    mixing = entropy.mean(axis=1)

    # 두 분석 시점 사이의 중간 연도
    t = (years[:-1] + years[1:]) / 2

    plt.figure(figsize=(10, 5))

    plt.plot(t, mixing, "o-",
             label="Eigenstate mixing entropy")

    plt.axvline(EVENT, color="red", linestyle="--")

    plt.ylim(0, 1)
    plt.xlabel("Year")
    plt.ylabel("Mixing entropy")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    return t, mixing