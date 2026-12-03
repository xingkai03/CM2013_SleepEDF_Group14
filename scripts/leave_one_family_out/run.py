import sys,json,glob,time,os,pickle
from pathlib import Path
import numpy as np,pandas as pd
S=Path(__file__).resolve().parents[1]; R=Path('/Users/fangxk2003/Documents/cm2013/SleepEDF/CM2013_SleepEDF_Group14'); OUT=S/'sel'/'ck'; OUT.mkdir(exist_ok=True)
sys.path[:0]=[str(R/'src'),str(S/'new')]
import extended_features_xingkai as E
from sleepedf.machine_learning import default_baseline
from sklearn.metrics import cohen_kappa_score,f1_score
G=R/'results/model_feature_grid_20261201'
prov=json.load(open(G/'rf_119/provenance.json')); FL=[f.strip("' ") for f in str(prov['features']).strip('[]').split(',')] if isinstance(prov['features'],str) else prov['features']
if not (OUT/'data.npz').exists():
    a=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(str(S/'parts43/*.pkl')))],ignore_index=True); b=pd.read_pickle(S/'new/all.pkl')
    d=a.merge(b[E.FEATURE_NAMES+['recording','epoch','stage','subject']],on=['recording','epoch'],suffixes=('','_b'),validate='1:1'); assert len(d)==360621 and (d.stage==d.stage_b).all()
    assert set(FL)<=set(d.columns) and len(FL)==119,len(FL)
    np.savez(OUT/'data.npz',X=d[FL].to_numpy(float),y=d.stage.to_numpy(str),g=d.subject.to_numpy(str),rec=d.recording.to_numpy(str),ep=d.epoch.to_numpy(int))
z=np.load(OUT/'data.npz'); X,y,g=z['X'],z['y'],z['g']
assert len(FL)==119==len(set(FL)) and not set(np.unique(g))&{'SC4'+s for s in '08 16 24 32 40 48 56 64 72 80'.split()}
plan=json.load(open(R/'results/real__P1_20261029T161038916244Z/checkpoint_manifest.json'))['fold_plan']
lucas=['eeg_rel_delta','eeg_rel_sigma','eeg_sef_95','eeg_zcr','eeg_dwt_d2_energy','emg_wl']
def fam(f):
    if f in lucas: return 'lucas'
    if f in E.FEATURE_NAMES: return 'new_'+f.split('_')[0]
    for k,t in (('skew','moments'),('kurt','moments'),('sigma_hilbert','sigma_env'),('spindle_hilbert','spindles'),('_sw_','slow_waves'),('_kc_','k_complex')):
        if k in f and f.split('_')[0] in('fpz','pz','eog'): return t
    return 'baseline'
FAM={f:fam(f) for f in FL}; FAMS=list(dict.fromkeys(sorted(FAM.values())))
def clf(nt): return default_baseline(seed=0,n_estimators=nt,imbalance='balanced').set_params(clf__n_jobs=-1)
IX={f:i for i,f in enumerate(FL)}; PRI={'baseline':0,'lucas':1}
def ranks(M):
    r=pd.DataFrame(M).rank().to_numpy(copy=True); r-=r.mean(0); s=np.sqrt((r*r).sum(0)); return (r.T@r)/np.outer(s,s)
def dedup(tr):
    C=np.abs(ranks(X[tr])); st=[np.abs(ranks(X[tr][y[tr]==s])) for s in('W','N1','N2','N3','REM')]
    mn=np.min([C]+st,0); order=sorted(FL,key=lambda f:(PRI.get(FAM[f],2 if not FAM[f].startswith('new') else 3),IX[f])); keep=[]
    for f in order:
        i=IX[f]
        if not any(C[i,IX[k]]>=.95 and mn[i,IX[k]]>=.90 for k in keep): keep.append(f)
    return [f for f in FL if f in keep]
def subj(yt,yp,gr):
    k,m=[],[]
    for s in np.unique(gr):
        q=gr==s; k.append(cohen_kappa_score(yt[q],yp[q])); m.append(f1_score(yt[q],yp[q],labels=['W','N1','N2','N3','REM'],average='macro',zero_division=0))
    return np.array(k),np.array(m)
def fit(tr,te,cols,nt):
    i=[IX[f] for f in cols]; return np.asarray(clf(nt).fit(X[np.ix_(tr,i)],y[tr]).predict(X[np.ix_(te,i)]))
def ck(name,fn):
    p=OUT/(name+'.pkl')
    if p.exists(): return pickle.load(open(p,'rb'))
    t=time.time(); v=fn(); tmp=p.with_suffix('.tmp'); pickle.dump(v,open(tmp,'wb')); tmp.replace(p); print(time.strftime('%H:%M:%S'),name,round(time.time()-t),'s',flush=True); return v
def inner_score(o,tr,cols,tag):
    def f():
        us=np.unique(g[tr]); out={}
        K,M={}, {}
        for q in range(3):
            tu=us[np.arange(len(us))%3==q]; a=tr[~np.isin(g[tr],tu)][::3]; b=tr[np.isin(g[tr],tu)]; p=fit(a,b,cols,100)
            for s in tu:
                r=g[b]==s; k,m=subj(y[b][r],p[r],g[b][r]); K[s],M[s]=k[0],m[0]
        return K,M
    return ck(f'in{o}_{tag}',f)
folds=[(np.flatnonzero(~np.isin(g,f['test_subjects'])),np.flatnonzero(np.isin(g,f['test_subjects']))) for f in plan]
def stage1(o):
    tr,te=folds[o]; D=ck(f'dedup{o}',lambda:dedup(tr)); fs=[x for x in FAMS if any(FAM[c]==x for c in D)]
    full=inner_score(o,tr,D,'full'); S_=sorted(full[0])
    v=lambda r,j:np.array([r[j][s] for s in S_])
    con={x:(v(full,0)-v(inner_score(o,tr,[c for c in D if FAM[c]!=x],'no_'+x),0)).mean() for x in fs}
    order=sorted(con,key=con.get); dropped=[];log=[]
    for x in order[:-1]:
        c=[q for q in D if FAM[q] not in dropped+[x]]; r=inner_score(o,tr,c,'drop_'+'_'.join(sorted(dropped+[x])))
        dk,dm=v(full,0)-v(r,0),v(full,1)-v(r,1); n=len(S_); se=lambda d:d.std(ddof=1)/np.sqrt(n)
        ok=dk.mean()<=se(dk) and dm.mean()<=se(dm); log.append((x,round(dk.mean(),4),round(se(dk),4),round(dm.mean(),4),round(se(dm),4),bool(ok)))
        if not ok: break
        dropped.append(x)
    res=dict(dedup=D,contrib=con,log=log,dropped=dropped,final=[c for c in D if FAM[c] not in dropped]); pickle.dump(res,open(OUT/f'sel{o}.pkl','wb')); return res
def outer(o,tag,cols): tr,te=folds[o]; return ck(f'out{o}_{tag}',lambda:fit(tr,te,cols,200))
if __name__=='__main__':
    if sys.argv[1]=='check':
        p=outer(0,'all119',FL); w=np.load(G/'rf_119/fold_01.npz'); te=folds[0][1]
        print('test idx same',np.array_equal(w['test_indices'],te),'labels',np.array_equal(w['y_true'],y[te]),'pred agreement',(w['y_pred'].astype(str)==p).mean()); print({k:sum(v==k for v in FAM.values()) for k in FAMS})
    else:
        for o in range(5):
            r=stage1(o); print('FOLD',o,len(r['dedup']),'->',len(r['final']),'dropped',r['dropped'],flush=True)
        for o in range(5):
            r=pickle.load(open(OUT/f'sel{o}.pkl','rb')); outer(o,'all119',FL); outer(o,'dedup',r['dedup']); outer(o,'selected',r['final'])
        for o in range(5):
            r=pickle.load(open(OUT/f'sel{o}.pkl','rb'))
            for x in FAMS: 
                c=[q for q in r['dedup'] if FAM[q]!=x]
                if len(c)<len(r['dedup']): outer(o,'no_'+x,c)
        print('ALL DONE',flush=True)
