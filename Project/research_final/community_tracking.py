import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def load_graph(year):
    with open(f"networks/graphite_{year}.pkl", "rb") as f:
        return pickle.load(f)

def temp_load_graph(start_year, end_year):
    with open(f"temp_networks/graphite_{start_year}-{end_year}.pkl", "rb") as f:
        return pickle.load(f)

def jaccard_similarity(c1, c2):
    return len(c1 & c2) / len(c1 | c2)

def freq(community, node_count, keyword):
    if keyword in community: return node_count[keyword]
    else: return 0

# 같은 community 내에
def normalize_freq(community, node_count):
    com_sum = sum(node_count[k] for k in community)

    return {
        k: node_count[k] / com_sum
        for k in community
    }

def growth_ratio(c1, c2, node_count1, node_count2):
    s1 = sum(node_count1[k] for k in c1)
    s2 = sum(node_count2[k] for k in c2)

    return s2 / s1

def similarity_matrix(communities1, communities2):

    matrix = np.zeros((
        len(communities1),
        len(communities2)
    ))

    for i, c1 in enumerate(communities1):
        for j, c2 in enumerate(communities2):
            matrix[i, j] = jaccard_similarity(c1, c2)

    return matrix

# Ai에게 요구: keyword의 출현 빈도를 반영한 weighted Jaccard similarity matrix를 계산하는 함수를 작성해달라고 함
def weighted_similarity_matrix(
        communities1, communities2,
        node_count1, node_count2, normalize=True):

    def get_freqs(community, node_count):
        if normalize:
            return normalize_freq(community, node_count)
        else:
            return {k: node_count[k] for k in community}

    freqs1 = [get_freqs(c, node_count1) for c in communities1]
    freqs2 = [get_freqs(c, node_count2) for c in communities2]

    matrix = np.zeros((
        len(communities1),
        len(communities2)
    ))

    for i, f1 in enumerate(freqs1):
        for j, f2 in enumerate(freqs2):

            keywords = f1.keys() | f2.keys()

            numerator = sum(
                min(f1.get(k, 0), f2.get(k, 0))
                for k in keywords
            )

            denominator = sum(
                max(f1.get(k, 0), f2.get(k, 0))
                for k in keywords
            )

            matrix[i, j] = numerator / denominator if denominator else 0

    return matrix

if __name__ == "__main__":
    os.chdir(os.path.abspath(os.path.dirname(__file__)))

    year = 1990
    #
    # data1 = load_graph(year)
    # data2 = load_graph(year + 1)

    data1 = temp_load_graph(1990,1992)
    data2 = temp_load_graph(1993,1995)
    # # 그냥 Jaccard similarity
    # matrix = similarity_matrix(
    #     data1["communities"],
    #     data2["communities"]
    # )

    # Weighted Jaccard similarity
    # Ai에게 요구: 두 기간의 weighted Jaccard similarity를 계산하여 heatmap으로 비교하는 코드를 작성해달라고 함
    matrix = weighted_similarity_matrix(
        data1["communities"],
        data2["communities"],
        data1["node_count"],
        data2["node_count"], normalize=True
    )

    plt.imshow(matrix, cmap="Blues", vmin=0, vmax=1)

    plt.colorbar(label="Jaccard similarity")
    plt.ylabel("1993-1995")
    plt.xlabel("1990-1992")

    plt.show()