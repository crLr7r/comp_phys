import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from collections import Counter
import preprocess as pre

os.chdir(os.path.abspath(os.path.dirname(__file__)))

# Ai에게 요구: 같은 논문에 등장한 keyword 쌍을 edge로 연결하고 출현 빈도의 기하평균으로 edge weight를 정규화하는 함수를 작성해달라고 함
def create_network(papers, min_count=1, min_node_count=3):
    # Counter 함수를 사용하여 node와 edge를 생성한다(dictionary 형태)
    node_count = Counter()
    edge_count = Counter()

    for paper in papers:
        keywords = {k["display_name"] for k in (paper["keywords"] or [])}
        # String 전처리
        keywords = pre.normalize_keyword(keywords)

        # keyword를 받아와 개수를 누적한다
        node_count.update(keywords)
        edge_count.update(combinations(sorted(keywords), 2))    # 같은 논문에 등장한 keyword들에 대해 각 pair당 edge를 생성

    # 방향 없는 그래프 자료구조 선택
    G = nx.Graph()

    for node, count in node_count.items():  #node_count.items() = [('keyword', 등장횟수)]
        if count >= min_node_count: # threshold값 미만으로 등장한 keyword는 버림
            G.add_node(node, count=count)

    for (k1, k2), count in edge_count.items():
        if count >= min_count and k1 in G and k2 in G:    # threshod 횟수 미만으로 같은 논문에 등장한 연결도 버림
            weight = count / np.sqrt(node_count[k1] * node_count[k2]) # 연결 강도를 정규화; 같이 등장한 횟수를 각각 등장한 횟수로 나눠줌
            G.add_edge(k1, k2,weight=weight,count=count)

    return G

# AI활용: 무방향 그래프 분석 방법을 물었고 Louvain algorithm을 소개받아 이를 구현하는 것을 도움 받음
def sort_communities(G):
    #test
    communities = nx.community.louvain_communities(
        G,
        weight="weight",
        resolution=1,
        seed=42
    )

    return G, communities

# AI활용: community를 하나의 노드로 취급할 수 있게 그래프를 modulate해달라고 함
# keyword 하나가 node -> community 하나가 node로 aggregation 진행
def aggregate_network(G, communities):
    node_count = nx.get_node_attributes(G, 'count')
    if not node_count:
        node_count = dict(G.degree(weight="weight"))

    H = nx.Graph()  # 새로운 graph
    membership = {} # 각 keyword가 어느 community에 속하는지 저장하는 딕셔너리

    for i, community in enumerate(communities):
        # membership update
        for node in community: membership[node] = i

        ranked = sorted(
            community,
            key=lambda n: node_count[n],
            reverse=True
        )

        H.add_node(
            i,
            size=len(community),
            keywords=list(community),
            label="\n".join(ranked[:3])
        )

    for k1, k2, data in G.edges(data=True):
        #각각의 keyword가 속했던 community i,j
        i = membership[k1]
        j = membership[k2]

        weight = data["weight"]

        # 기존 keyword들이 각각 가지고 있던 edge의 weight값을 다 더함
        # inter-community: node끼리 연결강도, intra-community: self-loop; 결속력
        if H.has_edge(i, j): H[i][j]["weight"] += weight
        else: H.add_edge(i, j, weight=weight)

    # community의 keyword개수에 weight가 영향을 받지 않게 정규화
    for i, j in H.edges:

        ni = H.nodes[i]["size"]
        nj = H.nodes[j]["size"]

        if i == j:
            denominator = ni * (ni - 1) / 2
        else:
            denominator = ni * nj

        if denominator > 0:
            H[i][j]["weight"] /= denominator

    return H

# consensus probability를 weight로 설정하여 graph를 설정
def create_consensus_network(P, T, keywords, threshold=0.2):

    G = nx.Graph()
    G.add_nodes_from(keywords)

    for i in range(len(keywords)):
        for j in range(i + 1, len(keywords)):
            # probability가 threshold 이상일 때만 edge로 연결
            if T[i, j] >= 50 and P[i, j] >= threshold:

                G.add_edge(
                    keywords[i],
                    keywords[j],
                    weight=P[i, j]
                )

    return G

def similarity_matrix(communities1, communities2):

    matrix = np.zeros((
        len(communities1),
        len(communities2)
    ))

    for i, c1 in enumerate(communities1):
        for j, c2 in enumerate(communities2):
            union = c1 | c2
            matrix[i, j] = len(c1 & c2) / len(union) if union else 0

    return matrix

def common_space_similarity(communities1, communities2):

    V1 = set().union(*communities1)
    V2 = set().union(*communities2)

    common = V1 & V2

    c1 = [c & common for c in communities1]
    c2 = [c & common for c in communities2]

    print("Vocabulary Jaccard:",
          len(common) / len(V1 | V2))

    return similarity_matrix(c1, c2)

def semantic_similarity_matrix(
        communities1, communities2, model):

    keywords = sorted(
        set().union(*communities1, *communities2)
    )

    vectors = model.encode(
        keywords,
        normalize_embeddings=True
    )
    vectors -= vectors.mean(axis=0)
    vectors /= np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )

    index = {k: i for i, k in enumerate(keywords)}

    # Ai에게 요구: community에 속한 keyword embedding의 평균을 구해 단위 벡터로 만드는 내부 함수를 작성해달라고 함
    def community_vector(community):

        ids = [index[k] for k in sorted(community)]

        v = vectors[ids].mean(axis=0)

        return v / np.linalg.norm(v)

    V1 = np.array([
        community_vector(c)
        for c in communities1
    ])

    V2 = np.array([
        community_vector(c)
        for c in communities2
    ])

    return (V1 @ V2.T) #** 2


# Ai에게 요구: 두 graph의 공통 좌표계에서 주변 keyword와의 연결을 반영한 community 벡터를 만들고 유사도를 계산하는 함수를 작성해달라고 함
def contextual_similarity_matrix(
        G1, G2, communities1, communities2, model=None):

    # 두 network에 공통으로 적용할 keyword 좌표계
    keywords = sorted(set(G1.nodes) | set(G2.nodes))
    index = {k: i for i, k in enumerate(keywords)}

    # Ai에게 요구: 공통 keyword 순서에 맞춰 adjacency matrix를 구성하고 각 행을 정규화하는 내부 함수를 작성해달라고 함
    def adjacency(G):
        G = G.copy()
        G.add_nodes_from(keywords)

        A = nx.to_scipy_sparse_array(
            G, nodelist=keywords,
            weight="weight", dtype=float
        )

        # Row normalization
        D = np.asarray(A.sum(axis=1)).ravel()
        D_inv = np.zeros_like(D)
        D_inv[D > 0] = 1 / D[D > 0]

        return A.multiply(D_inv[:, None]).tocsr()

    A1 = adjacency(G1)
    A2 = adjacency(G2)

    if model is not None:
        X = model.encode(
            keywords,
            normalize_embeddings=True
        )

        # Mean centering
        X -= X.mean(axis=0)
        X /= np.maximum(
            np.linalg.norm(X, axis=1, keepdims=True),
            1e-12
        )

        Y1 = A1 @ X
        Y2 = A2 @ X

    else:
        Y1, Y2 = A1, A2

    # Ai에게 요구: contextual vector를 community별로 평균하고 정규화하는 내부 함수를 작성해달라고 함
    def community_vectors(Y, communities):

        vectors = []

        for community in communities:
            ids = [index[k] for k in sorted(community)]

            v = np.asarray(
                Y[ids].mean(axis=0)
            ).ravel()

            norm = np.linalg.norm(v)

            vectors.append(v / max(norm, 1e-12))

        return np.array(vectors)

    V1 = community_vectors(Y1, communities1)
    V2 = community_vectors(Y2, communities2)

    return V1 @ V2.T

# Ai에게 요구: 양방향 community matching에서 최대 유사도와 첫 번째 및 두 번째 후보의 차이를 평균하는 함수를 작성해달라고 함
def matching_statistics(matrix):

    def evaluate(M):
        ranked = np.sort(M, axis=1)

        best = ranked[:, -1]
        second = ranked[:, -2]

        return {
            "best": np.mean(best),
            "contrast": np.mean(best - second)
        }

    forward = evaluate(matrix)
    backward = evaluate(matrix.T)

    return {
        k: (forward[k] + backward[k]) / 2
        for k in forward
    }