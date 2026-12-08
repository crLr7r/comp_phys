from pathlib import Path
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

import consensus as con
import network_analysis as na
import preprocess as pre
import energy_model as em
import visualization as vis

SUBJECT = 'superconductivity'

pre.SUBJECT = SUBJECT
vis.SUBJECT = SUBJECT
SUBJECT_CONFIG = {
    "graphite": {
        "reference": (1990, 1992),
        "end_year": 2016,
        "event_year": 2004,
    },
    "hgte": {
        "reference": (1993, 1995),
        "end_year": 2019,
        "event_year": 2007,
    },
    "higgs boson": {
        "reference": (1998, 2000),
        "end_year": 2024,
        "event_year": 2012,
    },
    "perovskite": {
    "reference": (1998, 2000),
    "end_year": 2024,
    "event_year": 2012,
    },

    "superconductivity": {
        "reference": (1994, 1996),
        "end_year": 2020,
        "event_year": 2008,
    },

    "laser cooling": {
        "reference": (1981, 1983),
        "end_year": 2007,
        "event_year": 1995,
    },
}
CFG = SUBJECT_CONFIG[SUBJECT]

REFERENCE = CFG["reference"]
END_YEAR = CFG["end_year"]
EVENT_YEAR = CFG["event_year"]
vis.EVENT = EVENT_YEAR

WINDOW = 2
PERIODS = [(y, y + WINDOW - 1)
           for y in range(REFERENCE[1] + 1, END_YEAR - WINDOW + 2, WINDOW)]
THRESHOLD = 0.2
MIN_NODE_COUNT = 3
MIN_AFFINITY = 0.1
LEGACY_CONFIG_SLOT = 1.0  # Keeps existing Hamiltonian cache configuration compatible.
CORE_WEIGHTED = True
MODEL_NAME = 'all-MiniLM-L6-v2'

# False: reuse saved results for the same configuration.
RECALCULATE = False
RECALCULATE_CONSENSUS = False
ALLOW_LEGACY_CACHE = False  # Plot old files only after checking their settings.
RUN_FLUCTUATION = False
RUN_NULL = False
SHOW_PLOTS = True
SHOW_CONSENSUS = False

ENERGIES = ('border', 'novelty')
OUTPUT = Path('energy_data')
CONFIG = (SUBJECT, REFERENCE, tuple(PERIODS), THRESHOLD, MIN_NODE_COUNT,
          MIN_AFFINITY, LEGACY_CONFIG_SLOT, CORE_WEIGHTED, MODEL_NAME)


# Ai에게 요구: 선택한 연구 주제의 지정 연도 범위에서 논문별 keyword 데이터를 불러오는 함수를 작성해달라고 함
def load_papers(start, end):
    papers = []
    for year in range(start, end + 1):
        df = pd.read_json(f'data/{SUBJECT}_{year}.json')
        papers.extend({'keywords': k} for k in df['keywords'])
    return papers

def save_pickle(name, data):
    with (OUTPUT / name).open('wb') as f:
        pickle.dump(data, f)

def load_pickle(name):
    with (OUTPUT / name).open('rb') as f:
        return pickle.load(f)

def save_summary(summary):
    summary.to_csv(OUTPUT / f'{SUBJECT}_energy_summary.csv', index=False)


# Ai에게 요구: keyword별 energy, affinity 및 cosine similarity를 CSV로 저장하고 평균과 유효 개수를 출력하는 함수를 작성해달라고 함
def save_results(period, result, reference):
    df = pd.DataFrame({
        'keyword': result['keywords'],
        **{f'{col}_energy': result[col] for col in ENERGIES},
        'contextual_valid': result['contextual_valid'],
        'affinity_valid': result['affinity_valid'],
    })
    for a in range(len(reference['labels'])):
        for col in ('cosine', 'affinity'):
            df[f'{col}_{a}'] = result[col][:, a]
    df.to_csv(OUTPUT / f'{SUBJECT}_keywords_{period[0]}_{period[1]}.csv',
              index=False, encoding='utf-8-sig')
    print(f'\n{period}: {len(df)} keywords')

    for col in ENERGIES:
        v = df[f'{col}_energy']
        print(f'{col}: {v.mean():.4f} (valid {v.count()}/{len(df)})')


def analyze(G, model, reference):
    return em.analyze_keywords(G, model, reference, min_affinity=MIN_AFFINITY)

def hamiltonian_data(G, result,
                     coupling_reference=None,
                     projection_weighted=True):

    B = result["affinity"]

    if projection_weighted:
        B = em.projection_weighted_affinity(
            B, result["novelty"]
        )

    onsite, EB, EN = em.onsite_energy(
        B,
        result["border"],
        result["novelty"]
    )

    J = em.effective_coupling(
        G, result["keywords"], B
    )

    H, scale = em.create_hamiltonian(
        onsite, J,
        coupling_reference=coupling_reference
    )

    eigenvalues, eigenvectors = np.linalg.eigh(H)

    return dict(
        H=H,
        J=J,
        onsite=onsite,
        border=EB,
        novelty=EN,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        mass=np.nansum(B, axis=0)
    ), scale


# Ai에게 요구: 초기 consensus community와 reference Hamiltonian을 구축한 뒤 각 2년 기간의 energy와 Hamiltonian 변화를 계산하고 저장하는 함수를 작성해달라고 함
def calculate(papers_by_period, model):
    print(f"\nSubject: {SUBJECT}")
    print(f"Reference: {REFERENCE}")
    print(f"Event year: {EVENT_YEAR}")

    for period, papers in papers_by_period.items():
        print(period, len(papers))

    con.save_consensus(*REFERENCE, SUBJECT, force=RECALCULATE_CONSENSUS)
    P, T, keywords = con.load_consensus(*REFERENCE, SUBJECT)
    G_con = na.create_consensus_network(P, T, keywords, threshold=THRESHOLD)
    _, communities = na.sort_communities(G_con)
    papers0 = papers_by_period[REFERENCE]
    G0 = na.create_network(papers0, min_node_count=MIN_NODE_COUNT)
    reference = em.create_reference_states(G0, P, T, keywords, communities,
                                           model, core_weighted=CORE_WEIGHTED)
    result0 = analyze(G0, model, reference)
    novelty_reference = np.nanmean(result0['novelty'])
    initial, scale = hamiltonian_data(G0, result0)
    records, hamiltonians = [], {}

    # Ai에게 요구: 각 2년 분석 기간에 대해 필요한 계산을 반복하는 부분을 작성해달라고 함
    for period in PERIODS:

        papers = papers_by_period[period]
        G = na.create_network(papers, min_node_count=MIN_NODE_COUNT)
        print(
            period,
            "papers:", len(papers),
            "nodes:", G.number_of_nodes(),
            "edges:", G.number_of_edges(),
            "density:", round(nx.density(G), 4)
        )
        result = analyze(G, model, reference)
        data, _ = hamiltonian_data(G, result, scale)
        data['delta_H'] = data['H'] - initial['H']
        hamiltonians[period] = data

        novelty_absolute = np.nanmean(result['novelty'])
        result['novelty'] = result['novelty'] - novelty_reference
        save_results(period, result, reference)
        records.append(dict(year=np.mean(period), start_year=period[0],
                            end_year=period[1], keyword_count=len(result['keywords']),
                            novelty_absolute=novelty_absolute,
                            **{col: np.nanmean(result[col]) for col in ENERGIES}))

    summary = pd.DataFrame(records)
    bundle = dict(H0=initial['H'], J0=initial['J'], initial=initial,
                  labels=reference['labels'], coupling_reference=scale,
                  hamiltonians=hamiltonians, novelty_reference=novelty_reference,
                  config=CONFIG)
    save_pickle(f'{SUBJECT}_reference.pkl', reference)
    save_pickle(f'{SUBJECT}_hamiltonians.pkl', bundle)
    save_summary(summary)
    return summary, bundle, reference

# Ai에게 요구: 저장된 reference consensus matrix로 network를 복원해 community별로 시각화하는 함수를 작성해달라고 함
def draw_initial_consensus():
    P, T, keywords = con.load_consensus(*REFERENCE, SUBJECT)
    G_con = na.create_consensus_network(
        P, T, keywords,
        threshold=THRESHOLD
    )
    _, communities = na.sort_communities(G_con)

    vis.draw_consensus_network(
        G_con,
        communities,
        title=f"{SUBJECT} consensus network ({REFERENCE[0]}-{REFERENCE[1]})"
    )

# Ai에게 요구: 각 분석 기간의 split-sample energy 평균 및 표준편차를 summary에 추가하는 함수를 작성해달라고 함
def add_fluctuation(summary, papers_by_period, model, reference, baseline):
    records = []

    for period in PERIODS:
        print(f'Fluctuation: {period}', flush=True)
        papers = papers_by_period[period]
        values = em.energy_fluctuation(
            papers, model, reference,
            novelty_reference=baseline, iterations=20, min_node_count=2,
            min_affinity=MIN_AFFINITY)
        records.append({f'{col}_{stat}': fn(values[col])
                        for col in ENERGIES
                        for stat, fn in [('mean', np.nanmean),
                                         ('std', lambda x: np.nanstd(x, ddof=1))]})
    for col, values in pd.DataFrame(records).items():
        summary[col] = values.to_numpy()
    save_summary(summary)


# Ai에게 요구: null sample에서 평균, 표준편차, 중앙 95% 범위, excess energy 및 Z-score를 계산해 summary에 추가하는 함수를 작성해달라고 함
def add_null_columns(summary, col, samples):
    samples = np.asarray(samples)  # periods x repetitions
    summary[f'{col}_null'] = np.nanmean(samples, axis=1)
    summary[f'{col}_null_std'] = np.nanstd(samples, axis=1, ddof=1)
    summary[f'{col}_null_lower'] = np.nanpercentile(samples, 2.5, axis=1)
    summary[f'{col}_null_upper'] = np.nanpercentile(samples, 97.5, axis=1)
    summary[f'{col}_excess'] = summary[col] - summary[f'{col}_null']
    std = summary[f'{col}_null_std']
    summary[f'{col}_z'] = summary[f'{col}_excess'] / std.where(std > 1e-12)


# Ai에게 요구: 기간별 논문 수에 대응하는 energy null model을 계산하고 그 결과를 summary에 저장하는 함수를 작성해달라고 함
def add_null_models(summary, papers_by_period, model, reference, baseline):
    null = em.energy_null_model(
        papers_by_period, PERIODS, model, reference, novelty_reference=baseline,
        iterations=50, min_node_count=MIN_NODE_COUNT, min_affinity=MIN_AFFINITY)
    for col in ('border', 'novelty'):
        add_null_columns(summary, col, [null[len(papers_by_period[p])][col]
                                        for p in PERIODS])
    save_summary(summary)


# Ai에게 요구: reference 대비 community별 on-site energy와 pair별 coupling 변화 및 eigenspectrum과 mixing entropy를 시각화하는 함수를 작성해달라고 함
def draw_hamiltonian(bundle):
    H0, J0 = bundle['H0'], bundle['J0']
    data = bundle['hamiltonians']
    years = [np.mean(p) for p in data]
    onsite = np.array([d['onsite'] for d in data.values()]) - np.diag(H0)
    coupling = (np.array([d['J'] for d in data.values()]) - J0) / bundle['coupling_reference']

    i, j = np.triu_indices(len(J0), 1)

    for values, labels, ylabel, ncol in [
        (onsite, [f'Community {i}' for i in range(len(H0))], 'Relative on-site energy', 1),
        (coupling[:, i, j],
         [f'{a}-{b}' for a, b in zip(i, j)], 'Relative coupling', 3),
    ]:
        plt.figure(figsize=(12, 5))
        for label, y in zip(labels, values.T):
            plt.plot(years, y, 'o-', label=label)
        plt.axvline(EVENT_YEAR, color='red', linestyle='--')
        plt.axhline(0, color='gray', linestyle='--')
        plt.ylabel(ylabel)
        plt.xlabel('Year')
        plt.legend(ncol=ncol)
        plt.tight_layout()
        plt.show()
    # vis.draw_relative_perturbation(H0, data)
    # vis.draw_coupling_decomposition(J0, data)
    # vis.draw_coupling_structure(J0, data)
    vis.draw_eigenspectrum(H0, data)
    vis.draw_reduced_eigenspectrum(H0, data)
    # vis.draw_eigenstate_overlap(data, n=3)
    # vis.draw_eigenstate_overlap(data, n=4)
    vis.draw_eigenstate_mixing(data)


# Ai에게 요구: 설정에 따라 저장된 결과를 재사용하거나 분석을 새로 수행하고 필요한 검증 및 그래프를 실행하는 함수를 작성해달라고 함
def main():
    os.chdir(Path(__file__).resolve().parent)
    OUTPUT.mkdir(exist_ok=True)
    cached = all((OUTPUT / name).exists() for name in
                 (f'{SUBJECT}_reference.pkl', f'{SUBJECT}_hamiltonians.pkl', f'{SUBJECT}_energy_summary.csv'))
    rebuild = RECALCULATE or not cached
    if not rebuild:
        bundle = load_pickle(f'{SUBJECT}_hamiltonians.pkl')
        if bundle.get('config') != CONFIG:
            legacy = 'config' not in bundle
            if not (legacy and ALLOW_LEGACY_CACHE and not RUN_FLUCTUATION and not RUN_NULL):
                raise ValueError('Saved configuration missing or changed. Set RECALCULATE=True for one run.')
            print('Warning: legacy cache settings are unverified; plotting only.')
        reference = load_pickle(f'{SUBJECT}_reference.pkl')
        summary = pd.read_csv(OUTPUT / f'{SUBJECT}_energy_summary.csv')
        summary = summary.loc[:, ~summary.columns.str.startswith('insertion')]
        if (list(zip(summary.start_year, summary.end_year)) != PERIODS
                or list(bundle['hamiltonians']) != PERIODS
                or list(bundle['labels']) != list(reference['labels'])):
            raise ValueError('Saved summary periods do not match PERIODS.')

    if rebuild or RUN_FLUCTUATION or RUN_NULL:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        papers = {p: load_papers(*p) for p in [REFERENCE] + PERIODS}
        if rebuild:
            summary, bundle, reference = calculate(papers, model)
        baseline = bundle['novelty_reference']
        if RUN_FLUCTUATION:
            add_fluctuation(summary, papers, model, reference, baseline)
        if RUN_NULL:
            add_null_models(summary, papers, model, reference, baseline)

    # Ai에게 요구: reference community의 index와 대표 keyword를 출력하는 반복문을 작성해달라고 함
    for i, label in enumerate(reference['labels']):
        print(i, label)
    print('Excluded communities:', reference['excluded'])
    print('S =\n', np.round(reference['S'], 3))
    print('Reference space rank:', reference['Q'].shape[1])
    print(summary)
    if SHOW_PLOTS:
        if SHOW_CONSENSUS: draw_initial_consensus()
        draw_hamiltonian(bundle)
        vis.draw_energy_trend(summary)
        if all(f'{c}_{s}' in summary for c in ENERGIES for s in ('mean', 'std')):
            vis.draw_energy_fluctuation(summary)
            # Ai에게 요구: 각 energy 항목의 검증 결과를 확인하거나 그래프를 출력하는 반복문을 작성해달라고 함
            for col in ENERGIES:
                print(f'{col}: {summary[col].corr(summary[f"{col}_mean"]):.4f}')
        # Ai에게 요구: 각 energy 항목의 검증 결과를 확인하거나 그래프를 출력하는 반복문을 작성해달라고 함
        for col in ENERGIES:
            if all(f'{col}_{s}' in summary for s in ('null', 'null_lower', 'null_upper', 'excess')):
                vis.draw_energy_null(summary, col)



if __name__ == '__main__':
    main()
