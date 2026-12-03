import sys;sys.argv=['x'];import run as r,pickle,numpy as np,pandas as pd,warnings;warnings.simplefilter('ignore')
from sklearn.metrics import cohen_kappa_score as K,f1_score,balanced_accuracy_score,confusion_matrix,recall_score
from scipy.stats import wilcoxon
from collections import Counter
L=['W','N1','N2','N3','REM']; y,g,rec=r.y,r.g,r.z['rec']
# sleep period: first..last expert non-Wake epoch +-30 min (60 epochs), per recording
sp=np.zeros(len(y),bool)
for q in np.unique(rec):
    i=np.flatnonzero(rec==q); n=np.flatnonzero(y[i]!='W'); sp[i[max(0,n[0]-60):n[-1]+61]]=True
def preds(tag):
    p=np.empty(len(y),object)
    for o,(tr,te) in enumerate(r.folds):
        f=r.OUT/f'out{o}_{tag}.pkl'
        if not f.exists(): return None
        p[te]=pickle.load(open(f,'rb'))
    return p.astype(str)
def grid(tag):
    p=np.empty(len(y),object)
    for o in range(5):
        w=np.load(r.G/tag/f'fold_0{o+1}.npz'); assert np.array_equal(w['y_true'],y[w['test_indices']]); p[w['test_indices']]=w['y_pred'].astype(str)
    return p.astype(str)
def panel(p,m):
    out=[]
    for s in np.unique(g):
        q=(g==s)&m; pr=[c for c in L if (y[q]==c).any()]
        out.append((K(y[q],p[q]),f1_score(y[q],p[q],labels=L,average='macro',zero_division=0),balanced_accuracy_score(y[q],p[q]),recall_score(y[q],p[q],labels=['N1'],average='macro',zero_division=0)))
    return pd.DataFrame(out,columns=['kappa','mf1','bacc','N1rec'],index=np.unique(g))
if __name__=='__main__':
    ALL=np.ones(len(y),bool); P={'rf_11 (grid)':grid('rf_11'),'rf_43 (grid)':grid('rf_43'),'all119':preds('all119'),'dedup':preds('dedup'),'selected':preds('selected')}
    print('all119 == grid rf_119:',(P['all119']==grid('rf_119')).mean())
    for nm,m in (('FULL NIGHT',ALL),('SLEEP PERIOD +-30',sp)):
        print('==',nm,int(m.sum())); A={k:panel(v,m) for k,v in P.items()}
        for k,a in A.items(): print(f'{k:14}','  '.join(f'{c} {a[c].mean():.3f}+-{a[c].std():.3f}' for c in a),'pooled k',round(K(y[m],P[k][m]),3))
        for a,b in (('dedup','all119'),('selected','all119'),('selected','dedup'),('selected','rf_43 (grid)'),('all119','rf_43 (grid)'),('dedup','rf_43 (grid)')):
            t=[f'{c}: {(A[a][c]-A[b][c]).mean():+.4f} sd {(A[a][c]-A[b][c]).std():.4f} better {int((A[a][c]>A[b][c]).sum())}' for c in('kappa','mf1','N1rec')]; print(a,'-',b,' | '.join(t),'wilcoxon k p=%.3g'%wilcoxon(A[a].kappa,A[b].kappa).pvalue)
    print('sizes',[(len(pickle.load(open(r.OUT/f'sel{o}.pkl','rb'))['dedup']),len(pickle.load(open(r.OUT/f'sel{o}.pkl','rb'))['final'])) for o in range(5)])
    Z=[pickle.load(open(r.OUT/f'sel{o}.pkl','rb')) for o in range(5)]
    c=Counter(f for z in Z for f in z['dedup']); print('always duplicates',[f for f in r.FL if c[f]==0]); print('sometimes',{f:c[f] for f in r.FL if 0<c[f]<5})
    print(pd.DataFrame([z['contrib'] for z in Z]).T.assign(mean=lambda d:d.mean(axis=1)).round(4).sort_values('mean').to_string())
    for z in Z: print(z['log'])
    print(pd.DataFrame(confusion_matrix(y,P['selected'],labels=L),L,L))
    A0=panel(P['dedup'],ALL)
    for f in r.FAMS:
        p=preds('no_'+f)
        if p is None: print('LOFO',f,'pending'); continue
        a=panel(p,ALL); s=[f'{c} {(A0[c]-a[c]).mean():+.4f} sd {(A0[c]-a[c]).std():.4f} worse w/o {int((A0[c]>a[c]).sum())}/68' for c in('kappa','mf1','N1rec')]; print('LOFO',f,sum(1 for c in r.FL if r.FAM[c]==f),' | '.join(s))
