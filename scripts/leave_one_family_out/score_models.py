import score as s,numpy as np,pandas as pd
r=s.r;ALL=np.ones(len(s.y),bool);rows=[]
def pr(m,t): return s.preds(t) if m=='rf' else s.preds.__call__(f'X') if False else load(m,t)
import pickle
def load(m,t):
    p=np.empty(len(s.y),object)
    for o,(a,te) in enumerate(r.folds): p[te]=pickle.load(open(r.OUT/f'{m}_out{o}_{t}.pkl','rb'))
    return p.astype(str)
for m in('rf','xgb','logreg','svm'):
    f=(lambda t:s.preds(t)) if m=='rf' else (lambda t:load(m,t))
    P={t:f(t) for t in['all119','dedup']+['no_'+x for x in r.FAMS]}
    if m!='rf': print(m,'all119==grid',(P['all119']==s.grid(f'{m}_119')).mean())
    A={t:s.panel(p,ALL) for t,p in P.items()}; B={t:s.panel(P[t],s.sp) for t in('all119','dedup')}
    for t in('all119','dedup'): print(m,t,{c:f'{A[t][c].mean():.3f}+-{A[t][c].std():.3f}' for c in A[t]},'sleep k %.3f+-%.3f'%(B[t].kappa.mean(),B[t].kappa.std()))
    d=A['dedup']-A['all119']; print('  dedup-all119',{c:f'{d[c].mean():+.4f}+-{d[c].std():.4f}' for c in('kappa','mf1')},int((d.kappa>0).sum()))
    T=[]
    for x in r.FAMS:
        e=A['dedup']-A['no_'+x]; T.append((x,f'{e.kappa.mean():+.4f}+-{e.kappa.std():.4f}',int((e.kappa>0).sum()),f'{e.mf1.mean():+.4f}+-{e.mf1.std():.4f}',f'{e.N1rec.mean():+.3f}',abs(e.kappa.mean())/e.kappa.std(),f'{e.kappa["SC457"]:+.3f}',f'{e.drop("SC457").kappa.mean():+.4f}',e.kappa.mean()))
    print(pd.DataFrame(T,columns=['fam','dk','worse/68','dmf1','dN1','|m|/sd','SC457','dk w/o SC457','k']).sort_values('k',ascending=False).drop(columns='k').round(2).to_string(index=False))
