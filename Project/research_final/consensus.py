import network_analysis as na
import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import pickle
import os
from pathlib import Path

# Ai에게 요구: 논문의 80%를 반복 추출해 Louvain clustering을 100회 수행하고 같은 community에 속할 확률을 consensus matrix로 계산하는 함수를 작성해달라고 함
def consensus_clustering(papers, iterations=100,
                         sample_ratio=0.8,
                         min_node_count=3,
                         reference_min_count=10):

    rng = random.Random(42)

    # 전체 논문으로 기준 keyword 및 community 생성
    G = na.create_network(
        papers,
        min_count=1,
        min_node_count=min_node_count
    )
    node_count = nx.get_node_attributes(G, "count")

    _, communities = na.sort_communities(G)

    # 기준 community 순서대로 keyword 정렬
    keywords = [
        k
        for community in communities
        for k in sorted(community)
        if node_count[k] >= reference_min_count
    ]

    index = {k: i for i, k in enumerate(keywords)}
    n = len(keywords)

    # 두 keyword가 같은 community에 속한 횟수
    M = np.zeros((n, n), dtype=int)

    # 두 keyword가 동시에 존재한 횟수
    T = np.zeros((n, n), dtype=int)

    for r in range(iterations):

        sample = rng.sample(
            papers,
            int(len(papers) * sample_ratio)
        )

        graph = na.create_network(
            sample,
            min_count=1,
            min_node_count=min_node_count
        )

        G_sample, communities_sample = \
            na.sort_communities(graph)

        # 이번 실험에 존재하는 기준 keyword
        ids = [
            index[k]
            for k in G_sample.nodes
            if k in index
        ]

        T[np.ix_(ids, ids)] += 1

        # 같은 community에 속한 keyword
        for community in communities_sample:

            ids = [
                index[k]
                for k in community
                if k in index
            ]

            M[np.ix_(ids, ids)] += 1

        print(f"{r + 1}/{iterations} completed")

    # Consensus matrix
    P = np.divide(
        M, T,
        out=np.full((n, n), np.nan),
        where=T > 0
    )

    return P, T, keywords

# Ai에게 요구: 지정한 기간의 논문을 불러와 consensus matrix를 계산하고 pkl로 저장하는 함수를 작성해달라고 함
def save_consensus(start_year, end_year, subject, force=False):

    os.chdir(os.path.abspath(os.path.dirname(__file__)))
    os.makedirs("consensus_data", exist_ok=True)

    PATH = f"consensus_data/{subject}_consensus_{start_year}_{end_year}.pkl"
    if Path(PATH).is_file() and not force: return

    papers = []

    for year in range(start_year, end_year + 1):
        df = pd.read_json(f"data/{subject}_{year}.json")
        papers.extend(df.to_dict(orient="records"))

    P, T, keywords = consensus_clustering(
        papers,
        iterations=100,
        sample_ratio=0.8
    )

    with open(PATH, "wb") as f:
        pickle.dump({
            "P": P,
            "T": T,
            "keywords": keywords
        }, f)

# Ai에게 요구: 저장된 consensus matrix와 관측 횟수, keyword 목록을 불러오는 함수를 작성해달라고 함
def load_consensus(start_year, end_year, subject):
    path = f"consensus_data/{subject}_consensus_{start_year}_{end_year}.pkl"

    with open(path, "rb") as f:
        data = pickle.load(f)

    return data["P"], data["T"], data["keywords"]

# save와 load를 한꺼번에
# Ai에게 요구: consensus 계산 및 저장, 불러오기, threshold 적용과 Louvain 분류를 한 번에 수행하는 함수를 작성해달라고 함
def get_consensus_communities(start_year, end_year, subject,
                              threshold=0.2):

    save_consensus(start_year, end_year, subject)
    P, T, keywords = load_consensus(start_year, end_year, subject)

    G = na.create_consensus_network(
        P, T, keywords, threshold=threshold
    )

    _, communities = na.sort_communities(G)

    return communities

# Ai에게 요구: 논문을 무작위로 두 집단으로 나누어 각각 consensus clustering을 수행하고 community의 재현성을 비교할 자료를 반환하는 함수를 작성해달라고 함
def split_consensus(start_year, end_year, subject,
                    seed=42, threshold=0.2):

    papers = []

    for year in range(start_year, end_year + 1):
        df = pd.read_json(f"data/{subject}_{year}.json")
        papers.extend(df.to_dict(orient="records"))

    rng = random.Random(seed)
    rng.shuffle(papers)

    mid = len(papers) // 2
    samples = [papers[:mid], papers[mid:]]

    results = []

    for sample in samples:

        P, T, keywords = consensus_clustering(
            sample,
            iterations=100,
            sample_ratio=0.8,
            min_node_count=2,
            reference_min_count=5
        )

        G = na.create_consensus_network(
            P, T, keywords, threshold=threshold
        )

        G_original = na.create_network(
            sample,
            min_count=1,
            min_node_count=2
        )
        _, communities = na.sort_communities(G)

        results.append({
            "P": P,
            "T": T,
            "keywords": keywords,
            "communities": communities,
            "G_original": G_original
        })

    return results


