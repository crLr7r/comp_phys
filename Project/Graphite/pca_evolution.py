from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent / 'energy_data'
EVENTS = {'graphite': 2004, 'perovskite': 2012, 'higgs boson': 2012,
          'superconductivity': 2008, 'laser cooling': 1995, 'hgte': 2007}
SUBJECTS = ['graphite', 'perovskite', 'higgs boson',
            'superconductivity', 'laser cooling']
# Set False for ALL subjects if insertion null models are not ready.
USE_EXCESS_INSERTION = False
INSERTION = 'insertion_excess' if USE_EXCESS_INSERTION else 'insertion'
FEATURES = ['border_rate', 'novelty_rate', INSERTION + '_rate',
            'onsite_velocity', 'coupling_velocity', 'mixing_entropy']


def extract_features(subject):
    summary = pd.read_csv(ROOT / f'{subject}_energy_summary.csv')
    with (ROOT / f'{subject}_hamiltonians.pkl').open('rb') as f:
        bundle = pickle.load(f)
    data = bundle['hamiltonians']
    periods = sorted(data)
    config = bundle.get('config')
    if config is not None and (config[0] != subject or list(config[2]) != periods):
        raise ValueError(f'{subject}: inconsistent cache configuration')
    if config is not None and config[1][0] != EVENTS[subject] - 14:
        print(f'WARNING: {subject}: reference offset differs from -14 years: {config[1]}')
    if USE_EXCESS_INSERTION and 'insertion_excess' not in summary:
        raise ValueError(f'{subject}: insertion_excess missing. Run insertion null model or set USE_EXCESS_INSERTION=False for all subjects.')
    summary = summary.set_index(['start_year', 'end_year'])
    if not summary.index.is_unique or set(summary.index) != set(periods):
        raise ValueError(f'{subject}: CSV and Hamiltonian periods differ')
    H0, J0 = bundle['H0'], bundle['J0']
    D0 = np.diag(H0)
    K = len(H0)
    mask = ~np.eye(K, dtype=bool)
    if K < 2 or np.linalg.norm(D0) <= 1e-12 or J0[mask].mean() <= 1e-12:
        raise ValueError(f'{subject}: invalid reference Hamiltonian')
    R0 = J0 / J0[mask].mean()
    records = []
    previous = None
    for period in periods:
        d = data[period]
        row = summary.loc[period]
        H, J, U = d['H'], d['J'], d['eigenvectors']
        if not all(np.isfinite(a).all() for a in (H, J, U)):
            raise ValueError(f'{subject} {period}: non-finite Hamiltonian data')
        D = np.diag(H)
        scale = J[mask].mean()
        if scale <= 1e-12:
            raise ValueError(f'{subject} {period}: invalid coupling scale')
        R = J / scale
        year = np.mean(period)
        energies = row[['border', 'novelty', INSERTION]].to_numpy(dtype=float)
        if not np.isfinite(energies).all():
            raise ValueError(f'{subject} {period}: non-finite energy')
        if previous is not None:
            year_prev, energies_prev, D_prev, R_prev, U_prev = previous
            dt = year - year_prev
            if dt != 2:
                raise ValueError(f'{subject} {period}: expected adjacent two-year windows')
            rates = (energies - energies_prev) / dt
            onsite = np.linalg.norm(D - D_prev) / (dt * np.linalg.norm(D0))
            structure = np.linalg.norm(R - R_prev) / (dt * np.linalg.norm(R0))
            F = np.abs(U_prev.conj().T @ U)**2
            mixing = -np.sum(F * np.log(np.clip(F, 1e-15, 1))) / (K * np.log(K))
            records.append(dict(subject=subject, start_year=period[0], end_year=period[1],
                                year=year, relative_year=year-EVENTS[subject],
                                event=period[0] <= EVENTS[subject] <= period[1],
                                border_rate=rates[0], novelty_rate=rates[1],
                                **{INSERTION + '_rate': rates[2]},
                                onsite_velocity=onsite, coupling_velocity=structure,
                                mixing_entropy=mixing))
        previous = (year, energies, D, R, U)
    df = pd.DataFrame(records)
    # The first period has no preceding analysis window.
    if df.empty:
        raise ValueError(f"{subject}: at least two windows required")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError(f'{subject}: missing/non-finite features after first period; inspect before PCA')
    return df


def main():
    df = pd.concat([extract_features(s) for s in SUBJECTS], ignore_index=True)
    # Compare identical relative windows across subjects, without interpolation.
    common = set.intersection(*(set(g.relative_year) for _, g in df.groupby('subject')))
    if not common:
        raise ValueError('No common relative windows; align reference periods first.')
    df = df[df.relative_year.isin(common)].copy()
    print('Insertion feature:', INSERTION)
    print(df.groupby('subject')['relative_year'].agg(['count', 'min', 'max']))
    X = df[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    if np.any(scaler.var_ <= 1e-15):
        print('WARNING: constant feature(s):', np.array(FEATURES)[scaler.var_ <= 1e-15])
    pca = PCA()
    Z = pca.fit_transform(X_std)
    for i in range(Z.shape[1]):
        df[f'PC{i+1}'] = Z[:, i]
    ratios = pca.explained_variance_ratio_
    print('Explained variance ratio:', np.round(ratios, 4))
    weights = pd.DataFrame(pca.components_.T, index=FEATURES,
                           columns=[f'PC{i+1}' for i in range(len(ratios))])
    print('PC coefficients:\n', weights.round(3))
    df.to_csv(ROOT / 'evolution_pca_features_scores.csv', index=False)
    weights.to_csv(ROOT / 'evolution_pca_components.csv')
    pd.DataFrame({'PC': weights.columns, 'explained_variance_ratio': ratios}).to_csv(ROOT / 'evolution_pca_variance.csv', index=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    for s, g in df.groupby('subject', sort=False):
        g = g.sort_values('year')
        line, = ax.plot(g.PC1, g.PC2, 'o-', label=s, alpha=.8)
        e = g[g.event]
        ax.scatter(e.PC1, e.PC2, marker='*', s=220, color=line.get_color(), edgecolor='black', zorder=5)
        ax.scatter(g.PC1.iloc[0], g.PC2.iloc[0], marker='s', color=line.get_color(), zorder=4)
        for _, r in g.iterrows():
            ax.annotate(f'{r.relative_year:+g}', (r.PC1, r.PC2), fontsize=7,
                        xytext=(4, 4), textcoords='offset points')
    ax.set(xlabel=f'PC1 ({ratios[0]:.1%})', ylabel=f'PC2 ({ratios[1]:.1%})',
           title='Structural evolution trajectories (star: event window; square: first window)')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(ROOT / 'evolution_pca_trajectory.png', dpi=200)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for s, g in df.groupby('subject', sort=False):
        for i, ax in enumerate(axes):
            ax.plot(g.relative_year, g[f'PC{i+1}'], 'o-', label=s)
    for i, ax in enumerate(axes):
        ax.axvline(0, color='red', linestyle='--'); ax.set_ylabel(f'PC{i+1}'); ax.grid(alpha=.2)
    axes[0].legend(); axes[-1].set_xlabel('Years relative to event (window midpoint)')
    fig.tight_layout(); fig.savefig(ROOT / 'evolution_pca_time.png', dpi=200)

    ax = weights.iloc[:, :2].plot.bar(figsize=(10, 5), rot=20)
    ax.set_ylabel('PC coefficient'); ax.axhline(0, color='gray', linewidth=.8)
    ax.figure.tight_layout(); ax.figure.savefig(ROOT / 'evolution_pca_loadings.png', dpi=200)
    plt.show()


if __name__ == '__main__':
    main()
