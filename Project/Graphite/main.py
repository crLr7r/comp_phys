from pathlib import Path
import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import consensus as con
import network_analysis as na
import preprocess as pre
import energy_model as em
import visualization as vis
import matplotlib.pyplot as plt

SUBJECT = "graphite"
REFERENCE = (1990, 1992)

PERIODS = [
    (year, year + 1)
    for year in range(REFERENCE[1] + 1, 2017, 2)
]
THRESHOLD = 0.2
MIN_AFFINITY = 0.1
GAMMA = 1.0
CORE_WEIGHTED = True


def load_papers(start, end):
    papers = []
    for year in range(start, end + 1):
        papers.extend(pd.read_json(f'data/{SUBJECT}_{year}.json').to_dict(orient='records'))
    return papers


def observed_keywords(papers):
    # Include rare keywords in historical vocabulary, not just graph nodes.
    seen = set()
    for paper in papers:
        seen.update(pre.normalize_keyword({k['display_name'] for k in (paper['keywords'] or [])}))
    return seen


def save_results(period, results, reference):
    df = pd.DataFrame({
        'keyword': results['keywords'],
        'border_energy': results['border'],
        'novelty_energy': results['novelty'],
        'insertion_energy': results['insertion'],
        'contextual_valid': results['contextual_valid'],
        'affinity_valid': results['affinity_valid'],
    })
    for a in range(len(reference['labels'])):
        df[f'cosine_{a}'] = results['cosine'][:, a]
        df[f'affinity_{a}'] = results['affinity'][:, a]
    path = Path('energy_data') / f'keywords_{period[0]}_{period[1]}.csv'
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'\n{period}: {len(df)} keywords')
    for col in ['border_energy', 'novelty_energy', 'insertion_energy']:
        print(f'{col}: {df[col].mean():.4f} (valid {df[col].count()}/{len(df)})')


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    Path('energy_data').mkdir(exist_ok=True)
    model = SentenceTransformer('all-MiniLM-L6-v2')

    con.save_consensus(*REFERENCE)
    P, T, keywords = con.load_consensus(*REFERENCE)
    G_con = na.create_consensus_network(P, T, keywords, threshold=THRESHOLD)
    _, communities = na.sort_communities(G_con)
    papers0 = load_papers(*REFERENCE)
    G0 = na.create_network(papers0, min_node_count=3)
    reference = em.create_reference_states(G0, P, T, keywords, communities, model,
                                           core_weighted=CORE_WEIGHTED)
    with open('energy_data/reference.pkl', 'wb') as f:
        pickle.dump(reference, f)
    print('Reference communities:')

    for a, label in enumerate(reference['labels']):
        print(a, label)

    print('Excluded communities:', reference['excluded'])
    print('S =\n', np.round(reference['S'], 3))
    print('Reference space rank:', reference['Q'].shape[1])

    seen = observed_keywords(papers0)
    records = []
    novelty_reference = None

    result0 = em.analyze_keywords(
        G0, model, reference,
        seen_keywords=None,
        min_affinity=MIN_AFFINITY,
        gamma=GAMMA
    )
    onsite0, EB0, EN0 = em.onsite_energy(
        result0["affinity"],
        result0["border"],
        result0["novelty"]
    )

    J0 = em.effective_coupling(
        G0,
        result0["keywords"],
        result0["affinity"]
    )

    H0, coupling_reference = em.create_hamiltonian(
        onsite0, J0
    )

    eigenvalues0, eigenvectors0 = np.linalg.eigh(H0)

    hamiltonians = {}
    novelty_reference = np.nanmean(result0["novelty"])

    papers_by_period = {}

    for period in [REFERENCE] + PERIODS:
        papers_by_period[period] = [
            {"keywords": p["keywords"]}
            for p in load_papers(*period)
        ]

    for period in PERIODS:

        if period == REFERENCE:
            papers = papers0
            G = G0
            history = None

        else:
            papers = papers_by_period[period]
            G = na.create_network(
                papers, min_node_count=3
            )
            history = seen

        result = em.analyze_keywords(
            G, model, reference,
            seen_keywords=history,
            min_affinity=MIN_AFFINITY,
            gamma=GAMMA
        )
        onsite, EB, EN = em.onsite_energy(
            result["affinity"],
            result["border"],
            result["novelty"]
        )

        J = em.effective_coupling(
            G,
            result["keywords"],
            result["affinity"]
        )

        H, _ = em.create_hamiltonian(
            onsite, J,
            coupling_reference=coupling_reference
        )

        eigenvalues, eigenvectors = np.linalg.eigh(H)

        delta_H = H - H0

        hamiltonians[period] = {
            "H": H,
            "J": J,
            "onsite": onsite,
            "border": EB,
            "novelty": EN,
            "delta_H": delta_H,
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors
        }
        # 절대 novelty energy 보존
        novelty_absolute = np.nanmean(result["novelty"])

        # 상대 novelty energy
        result["novelty"] -= novelty_reference

        # Keyword별 결과 저장
        save_results(period, result, reference)

        records.append({
            "year": (period[0] + period[1]) / 2,
            "start_year": period[0],
            "end_year": period[1],
            "keyword_count": len(result["keywords"]),

            "border": np.nanmean(result["border"]),
            "novelty": np.nanmean(result["novelty"]),
            "novelty_absolute": novelty_absolute,

            "insertion": (
                np.nanmean(result["insertion"])
                if period != REFERENCE else np.nan
            )
        })

        # 에너지 계산 이후에 과거 keyword 집합 갱신
        seen.update(observed_keywords(papers))

    summary = pd.DataFrame(records)
    with open("energy_data/hamiltonians.pkl", "wb") as f:

        pickle.dump({
            "H0": H0,
            "J0": J0,
            "labels": reference["labels"],
            "coupling_reference": coupling_reference,
            "hamiltonians": hamiltonians
        }, f)

    years = [
        (p[0] + p[1]) / 2
        for p in hamiltonians
    ]

    onsites = np.array([
        d["onsite"]
        for d in hamiltonians.values()
    ])

    plt.figure(figsize=(10, 5))

    for i in range(len(onsite0)):
        plt.plot(
            years,
            onsites[:, i] - onsite0[i],
            marker="o",
            label=f"Community {i}"
        )

    plt.axvline(2004, color="red", linestyle="--")
    plt.axhline(0, color="gray", linestyle="--")
    plt.ylabel("Relative on-site energy")
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 6))

    for i in range(len(J0)):
        for j in range(i + 1, len(J0)):
            values = [
                (d["J"][i, j] - J0[i, j])
                / coupling_reference
                for d in hamiltonians.values()
            ]

            plt.plot(
                years, values,
                marker=".",
                label=f"{i}-{j}"
            )

    plt.axvline(2004, color="red", linestyle="--")
    plt.axhline(0, color="gray", linestyle="--")
    plt.ylabel("Relative coupling")
    plt.legend(ncol=3)
    plt.show()

    D0 = np.diag(np.diag(H0))
    O0 = H0 - D0

    P_site_relative = []
    P_hop_relative = []

    for d in hamiltonians.values():
        delta = d["delta_H"]

        D = np.diag(np.diag(delta))
        O = delta - D

        P_site_relative.append(
            np.linalg.norm(D) / np.linalg.norm(D0)
        )

        P_hop_relative.append(
            np.linalg.norm(O) / np.linalg.norm(O0)
        )

    plt.plot(years, P_site_relative, "o-", label="On-site")
    plt.plot(years, P_hop_relative, "o-", label="Hopping")

    plt.axvline(2004, color="red", linestyle="--")
    plt.ylabel("Relative perturbation strength")
    plt.legend()
    plt.show()

    vis.draw_relative_perturbation(H0, hamiltonians)
    # summary.to_csv(
    #     "energy_data/energy_summary.csv",
    #     index=False
    # )

    print(summary)


    vis.draw_energy_trend(summary)
    #

    # shuffle을 통한 통계적 신뢰성 확보 --------------------------------------------
    # seen = observed_keywords(
    #     papers_by_period[REFERENCE]
    # )
    #
    # fluctuation_records = []
    #
    # for period in PERIODS:
    #     print(f"Analyzing {period}...", flush=True)
    #     papers = papers_by_period[period]
    #
    #     fluctuation = em.energy_fluctuation(
    #         papers, model, reference,
    #         seen_keywords=seen,
    #         novelty_reference=novelty_reference,
    #         iterations=20,
    #         min_node_count=2,
    #         min_affinity=MIN_AFFINITY,
    #         gamma=GAMMA
    #     )
    #
    #     record = {}
    #
    #     for col in ["border", "novelty", "insertion"]:
    #         record[f"{col}_mean"] = np.nanmean(
    #             fluctuation[col]
    #         )
    #
    #         record[f"{col}_std"] = np.nanstd(
    #             fluctuation[col], ddof=1
    #         )
    #
    #     fluctuation_records.append(record)
    #
    #     seen.update(observed_keywords(papers))
    #
    # summary = pd.concat(
    #     [
    #         summary.reset_index(drop=True),
    #         pd.DataFrame(fluctuation_records)
    #     ],
    #     axis=1
    # )
    summary = pd.read_csv("energy_data/energy_summary.csv")
    vis.draw_energy_fluctuation(summary)
    for col in ["border", "novelty", "insertion"]:
        r = np.corrcoef(
            summary[col],
            summary[f"{col}_mean"]
        )[0, 1]

        print(f"{col}: {r:.4f}")
    # summary.to_csv(
    #     "energy_data/energy_summary.csv",
    #     index=False
    # )
    null = em.insertion_null_model(
        papers_by_period,
        iterations=100,
        min_node_count=3,
        gamma=GAMMA
    )

    # 첫 번째 column은 reference period
    null = null[:, 1:]

    summary["insertion_null"] = np.nanmean(null, axis=0)
    summary["insertion_null_std"] = np.nanstd(null, axis=0, ddof=1)
    summary["insertion_excess"] = (summary["insertion"] - summary["insertion_null"])
    std = summary["insertion_null_std"].to_numpy()
    summary["insertion_z"] = np.divide(
        summary["insertion_excess"].to_numpy(),
        std,
        out=np.full(len(summary), np.nan),
        where=std > 1e-12
    )

    summary["insertion_null_lower"] = np.nanpercentile(null, 2.5, axis=0)
    summary["insertion_null_upper"] = np.nanpercentile(null, 97.5, axis=0)

    null = em.energy_null_model(
        papers_by_period, PERIODS,
        model, reference,
        novelty_reference=novelty_reference,
        iterations=50,
        min_node_count=3,
        min_affinity=MIN_AFFINITY
    )

    for col in ["border", "novelty"]:
        samples = [
            null[len(papers_by_period[p])][col]
            for p in PERIODS
        ]
        summary[f"{col}_null"] = [np.nanmean(s) for s in samples]
        summary[f"{col}_null_std"] = [np.nanstd(s, ddof=1) for s in samples]
        summary[f"{col}_null_lower"] = [np.nanpercentile(s, 2.5) for s in samples]
        summary[f"{col}_null_upper"] = [np.nanpercentile(s, 97.5) for s in samples]
        summary[f"{col}_excess"] = (summary[col] - summary[f"{col}_null"])
        summary[f"{col}_z"] = (summary[f"{col}_excess"]
                / summary[f"{col}_null_std"].replace(0, np.nan))

    summary.to_csv(
        "energy_data/energy_summary.csv",
        index=False
    )

    for col in ["border", "novelty", "insertion"]:
        vis.draw_energy_null(summary, col)
    # 미분값 보기------------------------------------------------
    # for col in ["border", "novelty", "insertion"]:
    #     rate = np.gradient(
    #         summary[col].to_numpy(),
    #         summary["year"].to_numpy()
    #     )
    #
    #     plt.plot(summary["year"], rate,
    #              marker="o", label=col)
    #
    # plt.axvline(2004, color="red", linestyle="--")
    # plt.axhline(0, color="gray", linestyle="--")
    # plt.legend()
    # plt.show()