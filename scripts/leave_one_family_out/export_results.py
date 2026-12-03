"""Export the leave-one-family-out runs into shareable files.

Run with the selection workspace (the folder holding run.py, score.py and ck/):
    python scripts/leave_one_family_out/export_results.py <workspace>/sel results/leave_one_family_out_20261201

Writes predictions.npz (stage codes for every development epoch, one array per
model and feature set), dedup_features.json, per_subject.csv and summary.csv.
"""
import json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd

sel, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(sel))
sys.argv = ['x']
import score as s  # noqa: E402  (imports run.py, which loads ck/data.npz)

r = s.r
out.mkdir(parents=True, exist_ok=True)
L = ['W', 'N1', 'N2', 'N3', 'REM']
code = {c: i for i, c in enumerate(L)}
fold = np.full(len(s.y), -1, np.int8)
for o, (_, te) in enumerate(r.folds):
    fold[te] = o + 1
assert (fold > 0).all()


def load(model, tag):
    p = np.empty(len(s.y), object)
    for o, (_, te) in enumerate(r.folds):
        f = r.OUT / (f'out{o}_{tag}.pkl' if model == 'rf' else f'{model}_out{o}_{tag}.pkl')
        if not f.exists():
            return None
        p[te] = pickle.load(open(f, 'rb'))
    return p.astype(str)


TAGS = ['all119', 'dedup', 'selected'] + ['no_' + x for x in r.FAMS]
arrays = dict(y_true=np.array([code[c] for c in s.y], np.int8), subject=s.g, recording=r.z['rec'],
              epoch=r.z['ep'], fold=fold, in_sleep_period=s.sp, stage_codes=np.array(L))
rows, summ = [], []
for m in ('rf', 'xgb', 'logreg', 'svm'):
    P = {t: load(m, t) for t in TAGS}
    P = {t: p for t, p in P.items() if p is not None}
    for t, p in P.items():
        arrays[f'{m}__{t}'] = np.array([code[c] for c in p], np.int8)
        a = s.panel(p, np.ones(len(s.y), bool))
        for subj, row in a.iterrows():
            rows.append(dict(model=m, feature_set=t, subject=subj, **row.to_dict()))
    A = {t: s.panel(P[t], np.ones(len(s.y), bool)) for t in P}
    for x in r.FAMS:
        e = A['dedup'] - A['no_' + x]
        n_feat = [sum(r.FAM[c] == x for c in pickle.load(open(r.OUT / f'sel{o}.pkl', 'rb'))['dedup']) for o in range(5)]
        summ.append(dict(model=m, family_removed=x, features_in_family_per_fold='/'.join(map(str, n_feat)),
                         kappa_lost_mean=e.kappa.mean(), kappa_lost_sd=e.kappa.std(),
                         subjects_worse_without=int((e.kappa > 0).sum()),
                         macro_f1_lost_mean=e.mf1.mean(), macro_f1_lost_sd=e.mf1.std(),
                         n1_recall_lost_mean=e.N1rec.mean()))
    d = A['dedup'] - A['all119']
    summ.append(dict(model=m, family_removed='(dedup vs all 119)', kappa_lost_mean=-d.kappa.mean(), kappa_lost_sd=d.kappa.std(),
                     subjects_worse_without=int((d.kappa < 0).sum()), macro_f1_lost_mean=-d.mf1.mean(), macro_f1_lost_sd=d.mf1.std()))
np.savez_compressed(out / 'predictions.npz', **arrays)
pd.DataFrame(rows).to_csv(out / 'per_subject.csv', index=False, float_format='%.6f')
pd.DataFrame(summ).to_csv(out / 'summary.csv', index=False, float_format='%.6f')
sel_info = [pickle.load(open(r.OUT / f'sel{o}.pkl', 'rb')) for o in range(5)]
json.dump(dict(feature_order=r.FL, family=r.FAM,
               folds=[dict(fold=o + 1, test_subjects=list(map(str, np.unique(s.g[te]))), dedup_features=z['dedup'])
                      for o, ((_, te), z) in enumerate(zip(r.folds, sel_info))]),
          open(out / 'dedup_features.json', 'w'), indent=1)
print('wrote', sorted(p.name for p in out.iterdir()))
