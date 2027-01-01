"""Summarise complete inductive runs against the existing matched fold metrics.
With --foldwise, seed-0 runs are also compared with the transductive runs that use train-only standardisation
(followup/results/foldwise); that removes the normalisation difference, but not the initialisation difference.
Schema contrasts are reported within the inductive runs and within the original runs.
No patient-level predictions, counts, or identifiers are read or exported.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t


def read(root, name, expected_config=None):
    paths = sorted((Path(root)/name).glob('fold*.json'), key=lambda p:int(p.stem[4:]))
    rows = [json.loads(p.read_text()) for p in paths]
    if [r['fold'] for r in rows] != list(range(10)) or any(r['run'] != name for r in rows):
        raise ValueError(f'{name}: expected exactly 10 distinct matching folds')
    if expected_config is not None and any(r.get('config') != expected_config for r in rows):
        raise ValueError(f'{name}: incomplete or inconsistent configuration')
    auc = np.array([r['auc_weighted'] for r in rows])
    if not np.all(np.isfinite(auc)) or np.any((auc < 0)|(auc > 1)):
        raise ValueError(f'{name}: invalid AUC')
    return auc


def compare(a,b):
    d = a-b
    mean = float(d.mean())
    se = float(np.sqrt((.1+.125)*d.var(ddof=1)))
    h = float(t.ppf(.975,9)*se)
    p = float(2*t.sf(abs(mean)/se,9)) if se else (1.0 if mean == 0 else 0.0)
    return dict(diff=mean,ci=[mean-h,mean+h],p_corr=p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inductive'); p.add_argument('original'); p.add_argument('output')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--foldwise',help='results folder holding MIMIC24_<variant>_foldstd')
    a = p.parse_args()
    if a.foldwise and a.seed != 0:
        p.error('--foldwise runs exist for seed 0 only')
    gbm = read(a.original,'MIMIC24_GBM')
    out,ind,orig = [],{},{}
    for v,L in [('sphn_ts',3),('caresm_ts',4),('caresm_comp',3)]:
        name = f'MIMIC24s{a.seed}_{v}_inductive_e2000'
        x = read(a.inductive,name,dict(seed=a.seed,layers=L,epochs=2000,protocol='inductive-v1'))
        base = f'MIMIC24_{v}' if a.seed == 0 else f'MIMIC24s{a.seed}_{v}'
        y = read(a.original,base)
        ind[v],orig[v] = x,y
        row = dict(variant=v,mean_auc=float(x.mean()),sd_auc=float(x.std(ddof=1)),
                   original_mean_auc=float(y.mean()),vs_original=compare(x,y),vs_gbm=compare(x,gbm))
        if a.foldwise and (Path(a.foldwise)/f'MIMIC24_{v}_foldstd').exists():
            row['vs_foldwise_transductive'] = compare(x,read(a.foldwise,f'MIMIC24_{v}_foldstd'))
        out.append(row)
    contrasts = [dict(contrast=f'{b} - {c}',inductive=compare(ind[b],ind[c]),original=compare(orig[b],orig[c]))
                 for b,c in [('caresm_ts','sphn_ts'),('caresm_comp','caresm_ts'),('caresm_comp','sphn_ts')]]
    out = dict(seed=a.seed,gbm_mean_auc=float(gbm.mean()),variants=out,schema_contrasts=contrasts)
    Path(a.output).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
