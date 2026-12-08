"""Joint paper-time permutation null, conditional on the saved reference basis.
Place alongside energy_model.py, network_analysis.py and preprocess.py.
Run once with N_NULL=10 for smoke testing, then increase to 100 or more.
"""
from pathlib import Path
import hashlib
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ENERGY = ROOT / 'energy_data'
OUT = ENERGY / 'final_analysis'
LEGACY_OUT = ENERGY / 'joint_null'
# Existing diagnostics can reproduce previous results without recomputation.
USE_SAVED_DIAGNOSTICS = True
EVENTS = {'graphite': 2004, 'perovskite': 2012, 'higgs boson': 2012,
          'superconductivity': 2008, 'laser cooling': 1995, 'hgte': 2007}
SUBJECTS = ['graphite', 'perovskite', 'higgs boson', 'superconductivity', 'laser cooling']
N_NULL = 50
SEED = 42
RECALCULATE_NULL = False
SHOW_PLOTS = True
STD_MIN = 1e-10
STATE = ['border', 'novelty', 'onsite_relative', 'coupling_structure', 'mixing_entropy']
EVOLUTION = ['border_rate', 'novelty_rate', 'onsite_velocity', 'coupling_velocity', 'mixing_entropy']


# Ai에게 요구: 저장된 pkl 파일을 불러오는 함수를 작성해달라고 함
def load_pickle(path):
    with path.open('rb') as f:
        return pickle.load(f)


# Ai에게 요구: 지정한 연구 주제와 분석 기간의 논문별 keyword를 불러오는 함수를 작성해달라고 함
def papers_for(period, subject):
    return [{'keywords': k} for y in range(period[0], period[1]+1)
            for k in pd.read_json(DATA / f'{subject}_{y}.json')['keywords']]


# Ai에게 요구: energy와 Hamiltonian으로부터 state 및 evolution의 각 5개 feature를 추출하는 함수를 작성해달라고 함
def feature_arrays(energies, hs, periods, bundle):
    """Both feature sets; first period omitted, mixing assigned to later window."""
    H0, J0 = bundle['H0'], bundle['J0']
    D0 = np.diag(H0)
    K = len(D0)
    mask = ~np.eye(K, dtype=bool)
    if K < 2 or np.linalg.norm(D0) <= STD_MIN or J0[mask].mean() <= STD_MIN:
        raise ValueError('Invalid reference Hamiltonian')
    R0 = J0 / J0[mask].mean()
    state, evolution = [], []
    prev = None
    for e, h, p in zip(energies, hs, periods):
        D, J, U = np.diag(h['H']), h['J'], h['eigenvectors']
        if not all(np.isfinite(a).all() for a in (D, J, U, e)) or J[mask].mean() <= STD_MIN:
            raise ValueError(f'Invalid energy or Hamiltonian at {p}')
        R = J / J[mask].mean()
        year = np.mean(p)
        if prev is not None:
            ep, Dp, Rp, Up, yp = prev
            dt = year - yp
            if dt != 2:
                raise ValueError('Expected consecutive two-year windows')
            F = np.abs(Up.conj().T @ U)**2
            mixing = -np.sum(F * np.log(np.clip(F, 1e-15, 1))) / (K*np.log(K))
            state.append([*e, np.linalg.norm(D-D0)/np.linalg.norm(D0),
                          np.linalg.norm(R-R0)/np.linalg.norm(R0), mixing])
            evolution.append([*((e-ep)/dt), np.linalg.norm(D-Dp)/(dt*np.linalg.norm(D0)),
                              np.linalg.norm(R-Rp)/(dt*np.linalg.norm(R0)), mixing])
        prev = (e, D, R, U, year)
    return np.asarray([state, evolution])


# Ai에게 요구: 기간별 논문 집합에서 고정 reference를 사용해 network와 Hamiltonian을 재계산하고 두 feature 배열을 반환하는 함수를 작성해달라고 함
def calculate_sequence(groups, periods, reference, bundle, model, config):
    import energy_model as em
    import network_analysis as na
    min_node, min_affinity = config[4:6]
    energies, hs = [], []
    for p, papers in zip(periods, groups):
        G = na.create_network(papers, min_node_count=min_node)
        r = em.analyze_keywords(G, model, reference, min_affinity=min_affinity)
        B = em.projection_weighted_affinity(r['affinity'], r['novelty'])
        onsite, _, _ = em.onsite_energy(B, r['border'], r['novelty'])
        J = em.effective_coupling(G, r['keywords'], B)
        H, _ = em.create_hamiltonian(onsite, J, coupling_reference=bundle['coupling_reference'])
        _, U = np.linalg.eigh(H)
        hs.append(dict(H=H, J=J, eigenvectors=U))
        energies.append(np.array([np.nanmean(r['border']),
                                  np.nanmean(r['novelty'])-bundle['novelty_reference']]))
    return feature_arrays(energies, hs, periods, bundle)


# Ai에게 요구: 코드 및 입력 파일의 해시를 계산해 null cache가 현재 분석과 호환되는지 확인하는 함수를 작성해달라고 함
def fingerprint(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p.name).encode())
        if p == Path(__file__).resolve():
            lines = p.read_text(encoding='utf-8').splitlines()
            h.update('\n'.join(line for line in lines if not line.startswith(('N_NULL =', 'RECALCULATE_NULL =', 'SHOW_PLOTS =', 'SUBJECTS =', 'USE_SAVED_DIAGNOSTICS ='))).encode())
            continue
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1024*1024), b''):
                h.update(chunk)
    return h.hexdigest()


# Ai에게 요구: 실제 feature를 계산하고 논문의 시간 배치를 반복 무작위화해 null 통계량, Z-score 및 경험적 p-value를 구하는 함수를 작성해달라고 함
def run_subject(subject):
    hp = ENERGY / f'{subject}_hamiltonians.pkl'
    rp = ENERGY / f'{subject}_reference.pkl'
    sp = ENERGY / f'{subject}_energy_summary.csv'
    bundle, reference = load_pickle(hp), load_pickle(rp)
    config = bundle.get('config')
    if config is None or config[0] != subject or len(config) != 9:
        raise ValueError(f'{subject}: missing/unsupported saved config; rebuild main results')
    periods = sorted(bundle['hamiltonians'])
    if list(config[2]) != periods or list(reference['labels']) != list(bundle['labels']):
        raise ValueError(f'{subject}: inconsistent saved reference or periods')
    summary = pd.read_csv(sp).set_index(['start_year', 'end_year'])
    if not summary.index.is_unique or set(summary.index) != set(periods):
        raise ValueError(f'{subject}: summary periods differ')
    observed = feature_arrays([summary.loc[p, ['border','novelty']].to_numpy(float)
                               for p in periods], [bundle['hamiltonians'][p] for p in periods], periods, bundle)
    years = [y for p in [config[1], *periods] for y in range(p[0], p[1]+1)]
    paths = [hp,rp,sp,Path(__file__).resolve(), *(ROOT / n for n in ['energy_model.py','network_analysis.py','preprocess.py']),
             *(DATA / f'{subject}_{y}.json' for y in years)]
    key = fingerprint(paths)
    cache = OUT / f'{subject}_null.npz'
    samples = []
    if cache.exists() and not RECALCULATE_NULL:
        with np.load(cache, allow_pickle=False) as c:
            if str(c['key']) == key and int(c['seed']) == SEED:
                samples = list(c['samples'])
    if len(samples) < N_NULL:
        import preprocess as pre
        import energy_model as em
        from sentence_transformers import SentenceTransformer
        pre.SUBJECT = subject
        model = SentenceTransformer(config[8])
        em.embedding_cache.clear()
        groups = [papers_for(p, subject) for p in periods]
        pool = [p for group in groups for p in group]
        sizes = [len(g) for g in groups]
        if min(sizes) <= 0:
            raise ValueError(f'{subject}: empty window')
        # Encode vocabulary once, in moderate batches; later calls reuse cache.
        vocab = sorted(set().union(*em.paper_keyword_sets(pool)))
        for start in range(0, len(vocab), 1024):
            em.encode_keywords(vocab[start:start+1024], model)
        print(f'{subject}: checking saved observed features', flush=True)
        check = calculate_sequence(groups, periods, reference, bundle, model, config)
        if not np.allclose(check, observed, atol=2e-5, rtol=2e-4):
            raise ValueError(f'{subject}: saved observed features disagree with current code/data; rerun main.py with correct settings')
        cuts = np.cumsum(sizes)[:-1]
        # Ai에게 요구: 논문을 기간별 표본 수에 맞추어 무작위 재배치하고 null feature를 반복 계산하는 부분을 작성해달라고 함
        for i in range(len(samples), N_NULL):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
            indices = np.split(rng.permutation(len(pool)), cuts)
            randomized = [[pool[j] for j in ids] for ids in indices]
            try:
                v = calculate_sequence(randomized, periods, reference, bundle, model, config)
            except (ValueError, np.linalg.LinAlgError) as exc:
                print(f'{subject}: invalid null replicate {i+1}: {exc}', flush=True)
                v = np.full_like(observed, np.nan)
            samples.append(v)
            # Atomic checkpoint, so interruption does not discard completed replicates.
            tmp = cache.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, key=key, seed=SEED, samples=np.asarray(samples))
            tmp.replace(cache)
            print(f'{subject}: null {i+1}/{N_NULL}', flush=True)
    else:
        print(f'{subject}: using cached null simulations', flush=True)
    null = np.asarray(samples[:N_NULL])
    good = np.isfinite(null).all(axis=(1,2,3))
    if good.sum() < max(3, int(np.ceil(.9*N_NULL))):
        raise ValueError(f'{subject}: too many invalid null simulations ({good.sum()}/{N_NULL})')
    null = null[good]
    mean, std = null.mean(0), null.std(0, ddof=1)
    lo, hi = np.percentile(null, [2.5,97.5], axis=0)
    z = np.divide(observed-mean, std, out=np.full_like(observed,np.nan), where=std>STD_MIN)
    # Two-sided empirical tail probability, not a Gaussian assumption.
    pval = np.minimum(1., 2*np.minimum((1+(null<=observed).sum(0))/(len(null)+1),
                                       (1+(null>=observed).sum(0))/(len(null)+1)))
    frames = []
    for m, names in enumerate([STATE, EVOLUTION]):
        rows = []
        for i,p in enumerate(periods[1:]):
            row = dict(subject=subject, start_year=p[0], end_year=p[1], year=np.mean(p),
                       relative_year=np.mean(p)-EVENTS[subject], event=p[0]<=EVENTS[subject]<=p[1], n_null=len(null))
            for j,n in enumerate(names):
                row.update({n: observed[m,i,j], n+'_null': mean[m,i,j], n+'_std':std[m,i,j],
                            n+'_lower':lo[m,i,j], n+'_upper':hi[m,i,j], n+'_z':z[m,i,j], n+'_p':pval[m,i,j]})
            rows.append(row)
        frames.append(pd.DataFrame(rows))
    return frames


# Ai에게 요구: 공통 상대 연도의 null Z-score에 PCA를 적용하고 score, coefficient, 설명 분산 및 그래프를 저장하는 함수를 작성해달라고 함
def plot_pca(df, names, tag):
    common = set.intersection(*(set(g.relative_year) for _,g in df.groupby('subject')))
    df = df[df.relative_year.isin(common)].copy().sort_values(['subject','year'])
    cols = [n+'_z' for n in names]

    X = df[cols].to_numpy(float)

    if not np.isfinite(X).all():
        raise ValueError(f'{tag}: undefined null Z score; inspect diagnostics (zero variance) before PCA')
    if len(df)<2 or np.var(X,axis=0).sum()<=STD_MIN:
        raise ValueError(f'{tag}: insufficient variation for PCA')

    # No second StandardScaler: retain magnitude in null standard deviations.
    pca = PCA()
    Z = pca.fit_transform(X)

    for i in range(Z.shape[1]): df[f'PC{i+1}'] = Z[:,i]
    weights = pd.DataFrame(pca.components_.T,index=names,columns=[f'PC{i+1}' for i in range(Z.shape[1])])
    ratios = pca.explained_variance_ratio_
    df.to_csv(OUT / f'{tag}_scores.csv', index=False)

    weights.to_csv(OUT / f'{tag}_components.csv')
    pd.Series(ratios,index=weights.columns,name='explained_variance_ratio').to_csv(OUT/f'{tag}_variance.csv')

    print(tag, '\n', weights.round(3), '\nVariance:', ratios.round(4))

    print('RMS null Z:', np.sqrt(np.mean(X**2,axis=0)).round(3))
    df[cols].corr().to_csv(OUT/f'{tag}_correlation.csv')

    fig, ax = plt.subplots(figsize=(10,7))
    for s,g in df.groupby('subject'):
        line, = ax.plot(g.PC1,g.PC2,'o-',label=s)
        e=g[g.event]; ax.scatter(e.PC1,e.PC2,marker='*',s=200,color=line.get_color(),edgecolor='black',zorder=5)

    ax.set(xlabel=f'PC1 ({ratios[0]:.1%})',ylabel=f'PC2 ({ratios[1]:.1%})',title=tag+' (null Z scores)'); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT/f'{tag}_trajectory.png',dpi=200)
    fig, axes = plt.subplots(2,1,figsize=(10,7),sharex=True)

    for s,g in df.groupby('subject'):
        for i,ax in enumerate(axes): ax.plot(g.relative_year,g[f'PC{i+1}'],'o-',label=s)
    for i,ax in enumerate(axes): ax.axvline(0,color='red',ls='--'); ax.set_ylabel(f'PC{i+1}'); ax.grid(alpha=.2)

    axes[0].legend(); axes[-1].set_xlabel('Years relative to event (window midpoint)')
    fig.tight_layout(); fig.savefig(OUT/f'{tag}_time.png',dpi=200)
    ax=weights.iloc[:,:2].plot.bar(rot=20,figsize=(10,5)); ax.set_ylabel('PC coefficient'); ax.figure.tight_layout(); ax.figure.savefig(OUT/f'{tag}_loadings.png',dpi=200)
    fig,axes=plt.subplots(3,2,figsize=(12,9),sharex=True)

    for n,ax in zip(names,axes.flat):
        for s,g in df.groupby('subject'): ax.plot(g.relative_year,g[n+'_z'],'o-',label=s)
        ax.axhline(0,color='gray',ls='--'); ax.axvline(0,color='red',ls='--'); ax.set_title(n)
    for ax in axes.flat[len(names):]: ax.set_visible(False)
    axes[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/f'{tag}_feature_z.png',dpi=200)
    return df


PCS = [f"PC{i}" for i in range(1, 6)]
MODELS = ["state_pca", "evolution_pca"]

# Ai에게 요구: 전체 PC 공간에서 subject들의 centroid로부터의 RMS 거리를 계산하는 함수를 작성해달라고 함
def dispersion(x):
    return np.sqrt(np.mean(np.sum((x-x.mean(axis=-2, keepdims=True))**2, axis=-1), axis=-1))


# Ai에게 요구: 각 subject에서 임의 시점을 독립 선택하는 모든 조합 및 동일 상대 시점의 dispersion을 계산하고 실제 event와 비교하는 함수를 작성해달라고 함
def analyze(df):
    groups = [g.sort_values('relative_year') for _, g in df.groupby('subject')]
    times = groups[0].relative_year.to_numpy()

    if len(groups) < 2 or any(not np.array_equal(g.relative_year.to_numpy(), times) for g in groups):
        raise ValueError('Subjects must have identical, unique time windows')

    if len(np.unique(times)) != len(times):
        raise ValueError('Duplicate time windows')
    X = np.stack([g[PCS].to_numpy(float) for g in groups])
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite PC scores')
    events = [np.flatnonzero(g.event.astype(str).str.lower().isin(['true','1'])) for g in groups]
    if any(len(e)!=1 for e in events) or len({e[0] for e in events}) != 1:
        raise ValueError('Exactly one common event window required')
    e = events[0][0]

    M, T, _ = X.shape
    observed = float(dispersion(X[:, e, :]))
    # Exact enumeration in batches, with replacement across independent subjects.
    total = T**M
    null = np.empty(total)

    # Ai에게 요구: 독립 pseudo-event의 모든 조합을 batch 단위로 계산하는 반복문을 작성해달라고 함
    for start in range(0, total, 20000):
        stop = min(start+20000,total)
        ids = np.array(np.unravel_index(np.arange(start,stop), (T,)*M)).T
        null[start:stop] = dispersion(X[np.arange(M)[None,:], ids])
    aligned = dispersion(X.transpose(1,0,2))
    tol = 1e-10*max(1,observed)
    return times, e, observed, null, aligned, np.mean(null<=observed+tol), np.mean(aligned<=observed+tol)


# Ai에게 요구: state 및 evolution의 event-level null 검정 결과를 histogram, 시간별 dispersion 및 CSV로 저장하는 함수를 작성해달라고 함
def event_tests():
    fig, axes = plt.subplots(len(MODELS),2,figsize=(12,7), squeeze=False)
    rows=[]
    for model, (a,b) in zip(MODELS,axes):
        df=pd.read_csv(OUT/f'{model}_scores.csv')
        t,e,d,null,aligned,p,p_sync=analyze(df)
        a.hist(null,bins=60,density=True,alpha=.75)
        a.axvline(d,color='red',ls='--',label=f'Observed = {d:.3f}')
        a.set(title=f'{model}\nIndependent pseudo-events: p = {p:.4f}',xlabel='Dispersion',ylabel='Density'); a.legend()
        b.plot(t,aligned,'o-'); b.axvline(t[e],color='red',ls='--'); b.scatter(t[e],d,marker='*',s=150,zorder=4)
        b.set(title=f'Common-age pseudo-events: rank fraction = {p_sync:.3f}',xlabel='Relative year',ylabel='Dispersion')
        np.save(OUT/f'{model}_event_null.npy',null)
        pd.DataFrame({'relative_year':t,'dispersion':aligned}).to_csv(OUT/f'{model}_event_aligned.csv',index=False)
        rows.append(dict(model=model,observed=d,n_combinations=len(null),p_independent_lower=p,p_common_age_lower=p_sync,n_common_windows=len(t),null_mean=null.mean(),null_q025=np.quantile(null,.025),null_q975=np.quantile(null,.975)))

    result=pd.DataFrame(rows)
    result.to_csv(OUT/'event_null_summary.csv',index=False)
    print(result.to_string(index=False))

    fig.tight_layout(); fig.savefig(OUT/'event_null.png',dpi=300);


# Ai에게 요구: 기존 null 진단 CSV에서 최종 feature만 불러오고 subject와 event alignment의 일관성을 확인하는 함수를 작성해달라고 함
def load_diagnostics(tag, names):
    path = LEGACY_OUT / f'{tag}_null_pca_diagnostics.csv'
    df = pd.read_csv(path)

    meta = ['subject', 'start_year', 'end_year', 'year', 'relative_year', 'event', 'n_null']
    cols = meta + [n + suffix for n in names for suffix in ('', '_null', '_std', '_lower', '_upper', '_z', '_p')]
    df = df.loc[df.subject.isin(SUBJECTS), cols].copy()

    if set(df.subject) != set(SUBJECTS):
        raise ValueError('Saved diagnostics lack selected subjects')

    if df.duplicated(['subject','relative_year']).any():
        raise ValueError('Duplicate diagnostic windows')

    for subject, g in df.groupby('subject'):
        if not np.allclose(g.relative_year, g.year-EVENTS[subject]):
            raise ValueError(f'{subject}: saved event alignment differs')
        if not np.array_equal(g.event.to_numpy(), ((g.start_year<=EVENTS[subject]) & (g.end_year>=EVENTS[subject])).to_numpy()):
            raise ValueError(f'{subject}: saved event flag differs')
    print(f'Reusing {path}; original null replicate counts: {sorted(df.n_null.unique())}')
    return df


# Ai에게 요구: state와 evolution의 상대 연도별 dispersion을 비교하는 그래프를 저장하는 함수를 작성해달라고 함
def draw_convergence():
    fig, axes = plt.subplots(2, 1, figsize=(10,7), sharex=True)
    for ax, tag in zip(axes, MODELS):
        df = pd.read_csv(OUT/f'{tag}_event_aligned.csv')
        ax.plot(df.relative_year, df.dispersion, 'o-')
        ax.axvline(0, color='red', ls='--'); ax.set_title(tag)
        ax.set_ylabel('Dispersion'); ax.grid(alpha=.25)
    axes[-1].set_xlabel('Years relative to event')
    fig.tight_layout(); fig.savefig(OUT/'convergence.png', dpi=300)


# Ai에게 요구: PC1과 PC2의 인접 기간 변화율 및 2차원 trajectory speed를 계산하고 저장하는 함수를 작성해달라고 함
def draw_pc_rate(df):
    fig, axes = plt.subplots(3,1,figsize=(10,10),sharex=True)
    rows = []
    for subject,g in df.groupby('subject'):
        g = g.sort_values('relative_year')
        t = g.relative_year.to_numpy()
        v = np.diff(g[['PC1','PC2']].to_numpy(),axis=0)/np.diff(t)[:,None]
        speed = np.linalg.norm(v,axis=1)
        for ax, y in zip(axes,[v[:,0],v[:,1],speed]): ax.plot(t[1:],y,'o-',label=subject)
        rows.append(pd.DataFrame(dict(subject=subject,relative_year=t[1:],PC1_rate=v[:,0],PC2_rate=v[:,1],PC_speed=speed)))
    for ax,label in zip(axes,['PC1 rate','PC2 rate','2D trajectory speed']):
        ax.set_ylabel(label); ax.axvline(0,color='red',ls='--'); ax.grid(alpha=.2)
    axes[0].legend(); axes[-1].set_xlabel('Years relative to event')
    fig.tight_layout(); fig.savefig(OUT/'state_pca_rate.png',dpi=300)
    pd.concat(rows,ignore_index=True).to_csv(OUT/'state_pca_rate.csv',index=False)


# Ai에게 요구: 기존 null 진단을 재사용하거나 새로 계산하고 state 및 evolution PCA와 event-level 검정을 순차적으로 실행하는 함수를 작성해달라고 함
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if USE_SAVED_DIAGNOSTICS and not RECALCULATE_NULL:
        frames = [load_diagnostics(tag,names) for tag,names in [('state',STATE),('evolution',EVOLUTION)]]
    else:
        if N_NULL<3: raise ValueError('N_NULL must be at least 3')
        results = [run_subject(s) for s in SUBJECTS]
        frames = [pd.concat([f[m] for f in results],ignore_index=True) for m in range(2)]
    scores = []
    # Ai에게 요구: 두 feature 모델의 진단 결과를 저장하고 각각 PCA를 적용하는 반복문을 작성해달라고 함
    for df,names,tag in zip(frames,[STATE,EVOLUTION],MODELS):
        df.to_csv(OUT/f'{tag}_diagnostics.csv',index=False)
        scores.append(plot_pca(df,names,tag))
    event_tests()
    draw_convergence()
    draw_pc_rate(scores[0])
    if SHOW_PLOTS: plt.show()
    else: plt.close('all')

if __name__ == '__main__':
    main()
