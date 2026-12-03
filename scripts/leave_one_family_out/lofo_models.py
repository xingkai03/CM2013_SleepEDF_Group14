import sys; MODE=sys.argv[1] if len(sys.argv)>1 else ''; sys.argv=['x']
import run as r,numpy as np,pickle,time,warnings; warnings.simplefilter('ignore')
from concurrent.futures import ProcessPoolExecutor
from sleepedf.machine_learning import make_model
X,y,g=r.X,r.y,r.g
def make(m):
    c=make_model({'xgb':'xgboost','logreg':'logistic_regression','svm':'rbf_svm'}[m],seed=0)
    if m=='xgb': c.set_params(estimator__n_jobs=8)
    return c
def task(a):
    m,o,tag,cols=a; p=r.OUT/f'{m}_out{o}_{tag}.pkl'
    if p.exists(): return
    t=time.time(); tr,te=r.folds[o]; i=[r.IX[f] for f in cols]
    if m=='svm': tr=np.sort(np.random.default_rng(0).choice(tr,30000,replace=False))   # same draw for every feature set
    v=np.asarray(make(m).fit(X[np.ix_(tr,i)],y[tr]).predict(X[np.ix_(te,i)])).astype(str); tmp=p.with_suffix('.tmp'); pickle.dump(v,open(tmp,'wb')); tmp.replace(p); print(time.strftime('%H:%M:%S'),p.stem,round(time.time()-t),flush=True)
def jobs(m):
    J=[]
    for o in range(5):
        D=pickle.load(open(r.OUT/f'sel{o}.pkl','rb'))['dedup']; J+=[(m,o,'all119',r.FL),(m,o,'dedup',D)]+[(m,o,'no_'+x,[c for c in D if r.FAM[c]!=x]) for x in r.FAMS if any(r.FAM[c]==x for c in D)]
    return J
if __name__=='__main__':
    if MODE=='check':
        for m in('xgb','logreg'):
            task((m,0,'all119',r.FL)); w=np.load(r.G/f'{m}_119/fold_01.npz'); print(m,'agreement with grid',(w['y_pred'].astype(str)==pickle.load(open(r.OUT/f'{m}_out0_all119.pkl','rb'))).mean(),flush=True)
        task(('svm',0,'all119',r.FL)); w=np.load(r.G/'svm_119/fold_01.npz'); print('svm agreement',(w['y_pred'].astype(str)==pickle.load(open(r.OUT/'svm_out0_all119.pkl','rb'))).mean())
    else:
        for m in('xgb','logreg'): [task(j) for j in jobs(m)]; print(m,'DONE',flush=True)
        with ProcessPoolExecutor(5) as ex: list(ex.map(task,jobs('svm'),chunksize=1))
        print('ALL DONE',flush=True)
