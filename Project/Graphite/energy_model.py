"""Effective research-state model (dimensionless energy proxies)."""
import numpy as np
import networkx as nx
from collections import Counter
import preprocess as pre
import network_analysis as na

embedding_cache = {}

# vector X 정규화
def normalize_rows(X):
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, norms, out=np.zeros_like(X), where=norms > 1e-12)

# graph G, model을 바탕으로 keyword space에서의 keyword들의 vector representation을 계산
def contextual_states(G, model, reference_mean=None):
    keywords = sorted(G.nodes)

    X = np.asarray(encode_keywords(keywords, model), dtype=float)
    if reference_mean is None:
        reference_mean = X.mean(axis=0)

    X = normalize_rows(X - reference_mean)
    # Structual Adjacency; A[i,j] = keyword i,j의 연결 강도(edge의 weight값)
    A = nx.to_scipy_sparse_array(G, nodelist=keywords, weight='weight', dtype=float)
    # 정규화용 대각행렬
    d = np.asarray(A.sum(axis=1)).ravel()
    # 최종 keyword vector
    Y = np.divide(A @ X, d[:, None], out=np.zeros_like(X), where=d[:, None] > 0)

    return keywords, Y, reference_mean

# consensus matrix로부터 각 keyword들의 community 소속 정도를 계산
def core_stability(P, T, keywords, communities, min_observations=50):
    index = {k: i for i, k in enumerate(keywords)}
    stability = {}
    for community in communities:
        ids = [index[k] for k in sorted(community)]
        for i in ids:
            valid = [j for j in ids if j != i and T[i, j] >= min_observations
                     and np.isfinite(P[i, j])]
            stability[keywords[i]] = float(np.mean(P[i, valid])) if valid else np.nan
    return stability

# 기준 community state 및 reference space 생성("unperturbed system")
def create_reference_states(G, P, T, keywords, communities, model,
                            min_observations=50, core_weighted=True):
    names, Y, mean = contextual_states(G, model)
    index = {k: i for i, k in enumerate(names)}

    stability = core_stability(P, T, keywords, communities, min_observations)
    states, labels, retained, excluded = [], [], [], []

    for community in communities:
        members = [k for k in sorted(community) if k in index
                   and np.linalg.norm(Y[index[k]]) > 1e-12
                   and np.isfinite(stability[k]) and stability[k] > 0]
        if len(members) < 2:
            excluded.append(sorted(community))
            continue

        weights = np.array([stability[k] if core_weighted else 1.0 for k in members])
        # Weight raw contextual vectors, not individually normalized vectors.
        v = weights @ Y[[index[k] for k in members]]
        norm = np.linalg.norm(v)

        if norm <= 1e-12:
            excluded.append(sorted(community))
            continue
        states.append(v / norm)
        labels.append(', '.join(sorted(members, key=lambda k: (-stability[k], k))[:3]))
        retained.append(members)

    if len(states) < 2:
        raise ValueError('At least two valid reference communities are needed')

    Phi = np.column_stack(states)
    U, singular, _ = np.linalg.svd(Phi, full_matrices=False)
    # Remove numerical null directions before forming the orthogonal projector.

    rank = np.count_nonzero(singular > singular[0] * 1e-10)
    Q = U[:, :rank]

    return dict(Phi=Phi, S=Phi.T @ Phi, Q=Q, mean=mean, labels=labels,
                communities=retained, stability=stability, excluded=excluded,
                core_weighted=core_weighted)


def keyword_affinity(K, Phi, min_affinity=0.1):

    # 기존 reference state와의 overlap
    cosine = np.clip(K @ Phi, -1, 1)

    # Non-orthogonal basis에서의 전개 계수
    coefficients = K @ np.linalg.pinv(Phi).T

    # 전개 계수의 절댓값 제곱
    a = np.abs(coefficients)**2
    total = a.sum(axis=1, keepdims=True)

    valid = (
        (np.linalg.norm(K, axis=1) > 1e-12)
        & (cosine.max(axis=1) >= min_affinity)
        & (total[:, 0] > 1e-12)
    )

    p = np.full_like(a, np.nan)
    p[valid] = a[valid] / total[valid]

    return cosine, p, valid

# Border energy 계산
def border_energy(p):
    valid = np.isfinite(p).all(axis=1)
    energy = np.full(len(p), np.nan)
    q = p[valid]
    energy[valid] = np.clip(-np.sum(q * np.log(np.maximum(q, 1e-300)), axis=1) / np.log(p.shape[1]), 0, 1)
    return energy

# Novelty energy(새로운 분야 emerge에 대한 에너지)계산
def novelty_energy(K, Q):
    energy = np.clip(1 - np.sum((K @ Q)**2, axis=1), 0, 1)
    energy[np.linalg.norm(K, axis=1) <= 1e-12] = np.nan

    return energy

# 새로운 keyword 등장
def insertion_energy(keywords, seen_keywords, gamma=1.0):
    # First observed in the available corpus, not historical invention.
    if seen_keywords is None:
        return np.full(len(keywords), np.nan)
    return gamma * np.array([k not in seen_keywords for k in keywords], dtype=float)


def analyze_keywords(G, model, reference, seen_keywords=None, min_affinity=0.1, gamma=1.0):
    keywords, Y, _ = contextual_states(G, model, reference['mean'])
    K = normalize_rows(Y)
    cosine, p, valid = keyword_affinity(K, reference['Phi'], min_affinity)
    return dict(keywords=keywords, cosine=cosine, affinity=p, affinity_valid=valid,
                border=border_energy(p), novelty=novelty_energy(K, reference['Q']),
                insertion=insertion_energy(keywords, seen_keywords, gamma),
                contextual_valid=np.linalg.norm(K, axis=1) > 1e-12)

# null model 반영 -----------------------------------------------------------------------------------
def paper_keyword_sets(papers):
    return [
        pre.normalize_keyword({
            k["display_name"]
            for k in (paper["keywords"] or [])
        })
        for paper in papers
    ]

def energy_null_model(
        papers_by_period, periods,
        model, reference,
        novelty_reference=0,
        iterations=50,
        min_node_count=3,
        min_affinity=0.1,
        seed=42):

    rng = np.random.default_rng(seed)

    # Reference period는 제외
    all_papers = [
        paper
        for period in periods
        for paper in papers_by_period[period]
    ]

    sizes = {
        len(papers_by_period[period])
        for period in periods
    }

    results = {}

    for size in sorted(sizes):

        border = []
        novelty = []

        for r in range(iterations):

            ids = rng.choice(
                len(all_papers),
                size=size,
                replace=False
            )

            sample = [all_papers[i] for i in ids]

            G = na.create_network(
                sample,
                min_count=1,
                min_node_count=min_node_count
            )

            result = analyze_keywords(
                G, model, reference,
                seen_keywords=None,
                min_affinity=min_affinity
            )

            border.append(
                np.nanmean(result["border"])
            )

            novelty.append(
                np.nanmean(result["novelty"])
                - novelty_reference
            )

            print(
                f"Null model ({size} papers): "
                f"{r+1}/{iterations}",
                flush=True
            )

        results[size] = {
            "border": np.array(border),
            "novelty": np.array(novelty)
        }

    return results


def insertion_null_model(papers_by_period,
                         iterations=100,
                         min_node_count=3,
                         gamma=1.0,
                         seed=42):

    periods = sorted(papers_by_period)

    # 기간별 논문 수 유지
    sizes = [len(papers_by_period[p]) for p in periods]

    # 전체 논문의 keyword 집합
    all_papers = [
        keywords
        for period in periods
        for keywords in paper_keyword_sets(
            papers_by_period[period]
        )
    ]

    rng = np.random.default_rng(seed)

    energies = np.full(
        (iterations, len(periods)), np.nan
    )

    for r in range(iterations):

        order = rng.permutation(len(all_papers))
        seen = set()
        offset = 0

        for t, size in enumerate(sizes):

            ids = order[offset:offset + size]
            offset += size

            count = Counter()

            for i in ids:
                count.update(all_papers[i])

            keywords = {
                k for k, n in count.items()
                if n >= min_node_count
            }

            if t > 0 and keywords:
                energies[r, t] = np.mean(
                    insertion_energy(
                        keywords, seen, gamma
                    )
                )

            # 희귀 keyword까지 history에 포함
            seen.update(count.keys())

    return energies

# Hamiltonian 구현 ------------------------------------------------------------------

def onsite_energy(B, border, novelty, lam=1.0):

    def weighted_energy(energy):

        valid = (
            np.isfinite(energy)
            & np.isfinite(B).all(axis=1)
        )

        weights = B[valid]
        mass = weights.sum(axis=0)

        return np.divide(
            weights.T @ energy[valid],
            mass,
            out=np.full(B.shape[1], np.nan),
            where=mass > 1e-12
        )

    E_B = weighted_energy(border)
    E_N = weighted_energy(novelty)

    onsite = E_B + lam * E_N

    return onsite, E_B, E_N

def effective_coupling(G, keywords, B):

    A = nx.to_scipy_sparse_array(
        G,
        nodelist=list(keywords),
        weight="weight",
        dtype=float
    )

    # Affinity가 정의되지 않은 keyword는 제외
    B = np.nan_to_num(B, nan=0.0)

    W = B.T @ (A @ B)

    mass = B.sum(axis=0)
    denominator = np.outer(mass, mass)

    J = np.divide(
        W,
        denominator,
        out=np.zeros_like(W),
        where=denominator > 1e-12
    )

    # Hopping은 서로 다른 site 사이에서만 정의
    np.fill_diagonal(J, 0)

    return J

def create_hamiltonian(onsite, J,
                       coupling_reference=None,
                       g=1.0):

    if coupling_reference is None:

        mask = ~np.eye(len(J), dtype=bool)
        coupling_reference = J[mask].mean()

    if coupling_reference <= 1e-12:
        raise ValueError("Invalid coupling reference")

    H = -g * J / coupling_reference

    np.fill_diagonal(H, onsite)

    return H, coupling_reference

def solve_hamiltonian(H):

    eigenvalues, eigenvectors = np.linalg.eigh(H)

    return eigenvalues, eigenvectors

def projection_weighted_affinity(B, novelty):

    q = np.clip(1 - novelty, 0, 1)

    B = np.nan_to_num(B, nan=0.0)
    q = np.nan_to_num(q, nan=0.0)

    return B * q[:, None]
# 신뢰성 검증 -------------------------------------------------------------------
def energy_fluctuation(papers, model, reference,
                       seen_keywords,
                       novelty_reference=0,
                       iterations=20,
                       min_node_count=2,
                       min_affinity=0.1,
                       gamma=1.0,
                       seed=42):

    rng = np.random.default_rng(seed)

    energies = {
        "border": [],
        "novelty": [],
        "insertion": []
    }

    for r in range(iterations):
        print(f"Split {r + 1}/{iterations}", flush=True)

        order = rng.permutation(len(papers))
        mid = len(order) // 2

        samples = [
            order[:mid],
            order[mid:]
        ]

        for ids in samples:

            sample = [papers[i] for i in ids]

            G = na.create_network(
                sample,
                min_count=1,
                min_node_count=min_node_count
            )

            result = analyze_keywords(
                G, model, reference,
                seen_keywords=seen_keywords,
                min_affinity=min_affinity,
                gamma=gamma
            )

            energies["border"].append(
                np.nanmean(result["border"])
            )

            energies["novelty"].append(
                np.nanmean(result["novelty"])
                - novelty_reference
            )

            energies["insertion"].append(
                np.nanmean(result["insertion"])
            )

    return {
        k: np.array(v)
        for k, v in energies.items()
    }

def encode_keywords(keywords, model):

    missing = sorted({
        k for k in keywords
        if k not in embedding_cache
    })

    if missing:
        vectors = model.encode(
            missing,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        embedding_cache.update(zip(missing, vectors))

    return np.array([
        embedding_cache[k] for k in keywords
    ])