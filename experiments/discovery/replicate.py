"""First-discovery replication. Calling with --run starts the locked case list."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import itertools,json,sys,hashlib,csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parents[2]
O=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'code'))
import worker as w
M=sorted({r['method'] for r in csv.DictReader((D/'results/rare_discovery.csv').open())})
cost=w.cost_matrix(2,'APS')
def pool_ids(d,fmt):
    y=np.load(D/'data/corpora'/f'{d}.npz')['y']
    ids=np.arange(len(y));pos=ids[y==1];neg=ids[y==0];n=fmt;z=2000-n
    rng=np.random.default_rng(20261208+(d=='APS')*100+fmt)
    if d=='APS':
        assert len(pos)>=25*n and len(neg)>=25*z
        positives=rng.permutation(pos)[:25*n].reshape(25,n)
        negatives=rng.permutation(neg)[:25*z].reshape(25,z)
    else:
        positives=[rng.choice(pos,n,replace=False) for _ in range(25)]
        negatives=[rng.choice(neg,z,replace=False) for _ in range(25)]
    pools=np.stack([rng.permutation(np.r_[a,b]) for a,b in zip(positives,negatives)])
    assert all(len(set(row))==2000 for row in pools)
    if d=='APS':assert len(np.unique(pools))==50000
    return pools
def discover(X,y,d,fold,seed,i,m):
    base=100000*fold+seed*1000
    counts=w.acquisition_counts(dict(module='rare',initial_size=i),len(y))
    L=np.random.default_rng(base).choice(len(y),i,replace=False)
    ref=np.random.default_rng(base+17).choice(np.setdiff1d(np.arange(len(y)),L),min(w.P['reference_cap'],len(y)-len(L)),replace=False)
    cost=w.cost_matrix(2,d)
    for step,count in enumerate(counts):
        hits=np.flatnonzero(y[L])
        if len(hits) or count==400:
            return dict(first=int(hits[0]+1) if len(hits) else None,end=int(count) if len(hits) else None,selected=L.tolist())
        remaining=np.setdiff1d(np.arange(len(y)),L)
        cand=np.random.default_rng(base+step*31+901).choice(remaining,min(w.P['candidate_cap'],len(remaining)),replace=False)
        (pc,pr,pl),xl,xt,_=w.fit_predict(X,y,L,[X[cand],X[ref],X[L]],2,base+step*101,'RF')
        size=counts[step+1]-count
        sel,_=w.acquire(m,pc,pr,size,cost,np.random.default_rng(base+step*31+997),xt[0],xl,y_l=y[L],p_l=pl,dataset=d,family='RF',cost=cost,X_reference=xt[1])
        assert len(sel)==len(set(sel))==size
        L=np.r_[L,cand[sel]]
def replay(arg):
    d,m=arg
    pref='rare_'+d+'_RF_0_1109_'+m+'_clean_0.005_5'
    old=json.loads((D/'replay'/(pref+'.json')).read_text())
    z=np.load(D/'data'/(old['data_key']+'.npz'))
    r=discover(z['X'],z['y'],d,0,1109,5,m)
    assert (r['first'],r['end'],r['selected'])==(old['first_fault_annotation'],old['first_fault_batch_end'],old['selected_final_indices'][:len(r['selected'])]),pref
def run_one(arg):
    d,n,f=arg
    path=DEST/f'{d}-{n}-{f}.json'
    if path.exists():return
    ids=np.load(O/f'{d}-{n}.npy')[f]
    z=np.load(D/'data/corpora'/f'{d}.npz')
    X=z['X'][ids];y=z['y'][ids]
    assert sum(y)==n
    seed=7919+f
    rows=[dict(dataset=d,faults=n,pool=f,seed=seed,initial=i,method=m,**discover(X,y,d,f,seed,i,m)) for i,m in itertools.product((5,20),M)]
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows));tmp.replace(path)
DEST=D/'replay/discovery'
if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    groups=list(itertools.product(('APS','AI4I'),(10,40)))
    for d,n in groups:
        assert np.array_equal(np.load(O/f'{d}-{n}.npy'),pool_ids(d,n))
    with ProcessPoolExecutor(max_workers=14) as ex:
        if '--verify-prefix' in sys.argv:
            list(ex.map(replay,itertools.product(('APS','AI4I'),M)))

        for _ in ex.map(run_one,[(d,n,f) for f in range(25) for d,n in groups]): pass
    print('Complete',flush=True)
