"""Effective research-state model (dimensionless energy proxies)."""
import numpy as np
import networkx as nx
import preprocess as pre
import network_analysis as na

embedding_cache = {}

# vector X 정규화
# Ai에게 요구: 행렬의 각 행 벡터를 단위 벡터로 정규화하되 영벡터는 그대로 두는 함수를 작성해달라고 함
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
# Ai에게 요구: keyword의 소속 안정성을 가중치로 community 대표 벡터를 만들고 SVD로 reference space의 직교기저를 구하는 함수를 작성해달라고 함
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


# Ai에게 요구: 비직교 reference basis에 대해 pseudoinverse로 전개 계수를 구하고 절댓값 제곱을 정규화해 affinity를 계산하는 함수를 작성해달라고 함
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
# Ai에게 요구: keyword가 여러 community에 걸쳐 분포하는 정도를 정규화된 Shannon entropy로 측정하는 함수를 작성해달라고 함
def border_energy(p):
    valid = np.isfinite(p).all(axis=1)
    energy = np.full(len(p), np.nan)
    q = p[valid]
    energy[valid] = np.clip(-np.sum(q * np.log(np.maximum(q, 1e-300)), axis=1) / np.log(p.shape[1]), 0, 1)
    return energy

# Novelty energy(새로운 분야 emerge에 대한 에너지)계산
# Ai에게 요구: keyword 벡터의 reference space에 대한 직교투영 잔차의 제곱을 계산하는 함수를 작성해달라고 함
def novelty_energy(K, Q):
    energy = np.clip(1 - np.sum((K @ Q)**2, axis=1), 0, 1)
    energy[np.linalg.norm(K, axis=1) <= 1e-12] = np.nan

    return energy

# 새로운 keyword 등장
# Ai에게 요구: 고정된 reference를 이용해 각 keyword의 contextual vector, affinity, border 및 novelty energy를 한꺼번에 계산하는 함수를 작성해달라고 함
def analyze_keywords(G, model, reference, min_affinity=0.1):
    keywords, Y, _ = contextual_states(G, model, reference['mean'])
    K = normalize_rows(Y)
    cosine, p, valid = keyword_affinity(K, reference['Phi'], min_affinity)
    return dict(keywords=keywords, cosine=cosine, affinity=p, affinity_valid=valid,
                border=border_energy(p), novelty=novelty_energy(K, reference['Q']),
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

# Ai에게 요구: reference 이후 논문을 한데 모아 원래 표본 크기만큼 반복 무작위 추출하고 border 및 novelty energy의 null distribution을 구하는 함수를 작성해달라고 함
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


# Hamiltonian 구현 ------------------------------------------------------------------

# Ai에게 요구: community affinity를 가중치로 border와 novelty energy를 평균하여 on-site energy를 정의하는 함수를 작성해달라고 함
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

# Ai에게 요구: keyword adjacency를 B.T @ A @ B로 community 수준으로 축약하고 affinity 합의 곱으로 정규화한 coupling을 계산하는 함수를 작성해달라고 함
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
# Ai에게 요구(구현 목적을 바탕으로 재구성): 논문을 반복적으로 두 절반으로 나누어 border와 novelty energy의 표본 변동을 확인하는 함수를 작성해달라고 함
def energy_fluctuation(papers, model, reference,
                       novelty_reference=0,
                       iterations=20,
                       min_node_count=2,
                       min_affinity=0.1,
                       seed=42):

    rng = np.random.default_rng(seed)

    energies = {
        "border": [],
        "novelty": []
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
                min_affinity=min_affinity
            )

            energies["border"].append(
                np.nanmean(result["border"])
            )

            energies["novelty"].append(
                np.nanmean(result["novelty"])
                - novelty_reference
            )


    return {
        k: np.array(v)
        for k, v in energies.items()
    }

# Ai에게 요구: SentenceTransformer로 keyword를 embedding하되 이미 계산한 벡터는 cache에서 재사용하는 함수를 작성해달라고 함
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