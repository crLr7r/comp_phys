from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PATH = Path(__file__).resolve().parent / 'energy_data' / 'joint_null'
MODELS = ['state_no_insertion_pca', 'evolution_no_insertion_pca']
PCS = [f'PC{i}' for i in range(1, 6)]


def dispersion(x):
    return np.sqrt(np.mean(np.sum((x-x.mean(axis=-2, keepdims=True))**2, axis=-1), axis=-1))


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
    for start in range(0, total, 20000):
        stop = min(start+20000,total)
        ids = np.array(np.unravel_index(np.arange(start,stop), (T,)*M)).T
        null[start:stop] = dispersion(X[np.arange(M)[None,:], ids])
    aligned = dispersion(X.transpose(1,0,2))
    tol = 1e-10*max(1,observed)
    return times, e, observed, null, aligned, np.mean(null<=observed+tol), np.mean(aligned<=observed+tol)


def main():
    fig, axes = plt.subplots(len(MODELS),2,figsize=(12,7), squeeze=False)
    rows=[]
    for model, (a,b) in zip(MODELS,axes):
        df=pd.read_csv(PATH/f'{model}_scores.csv')
        t,e,d,null,aligned,p,p_sync=analyze(df)
        a.hist(null,bins=60,density=True,alpha=.75)
        a.axvline(d,color='red',ls='--',label=f'Observed = {d:.3f}')
        a.set(title=f'{model}\nIndependent pseudo-events: p = {p:.4f}',xlabel='Dispersion',ylabel='Density'); a.legend()
        b.plot(t,aligned,'o-'); b.axvline(t[e],color='red',ls='--'); b.scatter(t[e],d,marker='*',s=150,zorder=4)
        b.set(title=f'Common-age pseudo-events: rank fraction = {p_sync:.3f}',xlabel='Relative year',ylabel='Dispersion')
        np.save(PATH/f'{model}_event_null.npy',null)
        pd.DataFrame({'relative_year':t,'dispersion':aligned}).to_csv(PATH/f'{model}_event_aligned.csv',index=False)
        rows.append(dict(model=model,observed=d,n_combinations=len(null),p_independent_lower=p,p_common_age_lower=p_sync,n_common_windows=len(t),null_mean=null.mean(),null_q025=np.quantile(null,.025),null_q975=np.quantile(null,.975)))
    result=pd.DataFrame(rows)
    result.to_csv(PATH/'event_null_summary.csv',index=False)
    print(result.to_string(index=False))
    fig.tight_layout(); fig.savefig(PATH/'event_null.png',dpi=300); plt.show()

if __name__=='__main__':
    main()
