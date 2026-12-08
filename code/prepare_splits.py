"""Label-aware benchmark partitioning, separate from label-blind acquisition.

No fitted preprocessing is applied. Group IDs, when present, remain disjoint.
PMSM deliberately reports a narrower, purged within-recording evaluation.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split,GroupShuffleSplit

R=Path(__file__).resolve().parents[1]
C=R/'data/corpora'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def subset(ids,y,n,seed):
    ids=np.asarray(ids)
    if len(ids)<=n:return ids
    return train_test_split(ids,train_size=n,random_state=seed,stratify=y[ids])[0]

def partitions(name,z,meta,P,pilot=False):
    y=z['y'];allids=np.arange(len(y));k=len(np.unique(y));seeds=P['splits']
    out=[]
    if name=='PMSM':
        seq=z['source_sequence']
        for f,seed in enumerate(seeds):
            val=[];purged=[]
            for cls in range(k):
                ids=allids[y==cls]
                ids=ids[np.argsort(seq[ids])]
                blocks=np.array_split(ids,len(seeds))
                block=blocks[f]
                lo,hi=seq[block].min(),seq[block].max()
                val.extend(block)
                purged.extend(ids[(seq[ids]>=lo-9)&(seq[ids]<=hi+9)])
            va=np.sort(val);tr=np.setdiff1d(allids,purged)
            out.append((tr,va,{'split_type':'purged_within_recording_block',
                              'purge_rows_each_side':9,'independent_run_evaluation':False}))
    elif name=='APS':
        if pilot:
            tr,va=train_test_split(allids,test_size=.2,random_state=34109,stratify=y)
            out=[(tr,va,{'split_type':'development_training_only'})]
        else:
            assert (R/'protocol.json').exists()
            assert (C/'APS_official_test.npz').exists()
            # Five training-pool draws, not five independent official test sets.
            out=[(allids,None,{'split_type':'official_test_shared_training_pool_draw',
                              'independent_test_sets':1}) for _ in seeds]
    elif meta.get('group_split')=='leave_condition_out':
        field=meta.get('condition_field','loads')
        assert field in z
        for condition in np.unique(z[field]):
            va=allids[z[field]==condition];tr=allids[z[field]!=condition]
            assert len(np.unique(y[tr]))==len(np.unique(y[va]))==k
            out.append((tr,va,{'split_type':'leave_condition_out','condition_field':field,'held_out_condition':str(condition)}))
    elif 'groups' in z:
        groups=z['groups'];ug=np.unique(groups)
        assert len(ug)>=2
        homogeneous=all(len(np.unique(y[groups==g]))==1 for g in ug)
        seen=set()
        for f,seed in enumerate(seeds):
            chosen=None
            for attempt in range(1000):
                rng=np.random.default_rng(seed+attempt*1009)
                if homogeneous:
                    held=[]
                    for cls in range(k):
                        cg=np.unique(groups[y==cls])
                        if len(cg)<2:
                            raise ValueError(f'{name}: class {cls} has fewer than two source groups')
                        n=max(1,min(len(cg)-1,int(np.ceil(.2*len(cg)))))
                        held.extend(rng.choice(cg,n,replace=False))
                    va=allids[np.isin(groups,held)];tr=allids[~np.isin(groups,held)]
                else:
                    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+attempt*1009).split(allids,y,groups))
                key=tuple(sorted(str(x) for x in np.unique(groups[va])))
                if key in seen:continue
                if len(np.unique(y[tr]))==k and len(np.unique(y[va]))==k:
                    chosen=(tr,va,{'split_type':'repeated_group_holdout','group_unit':meta.get('group_unit','source group'),'unique_held_out_groups':len(key)})
                    seen.add(key);break
            if chosen is None:
                if out:break
                raise ValueError(name+': no class-covered disjoint group partition')
            out.append(chosen)
    else:
        # Stratified disjoint folds describe rows; no independent run claim is inferred.
        splitter=StratifiedKFold(n_splits=min(5,int(np.bincount(y).min())),shuffle=True,random_state=seeds[0])
        for tr,va in splitter.split(allids,y):
            out.append((tr,va,{'split_type':'stratified_row_fold','independent_run_evaluation':False}))
    return out

def prepare(pilot=False, selected=None):
    P=json.loads((R/'protocol.json').read_text());metadata={};splitmeta=[];rare=[];shift=[]
    names=['PMSM','AI4I','APS'] if pilot else json.loads((R/'dataset_roster.json').read_text())['datasets']
    for name in selected or names:
        z=np.load(C/(name+'.npz'));meta=json.loads((C/(name+'.json')).read_text())
        X,y=z['X'],z['y'];k=len(np.unique(y));splits=partitions(name,z,meta,P,pilot)
        meta['splits']=[]
        for f,(train_all,va,info) in enumerate(splits):
            seed=P['splits'][f]
            tr=subset(train_all,y,P['pool_cap'],seed+10)
            if name=='APS' and not pilot:
                t=np.load(C/'APS_official_test.npz');V,v=t['X'],t['y'];vids=len(y)+np.arange(len(v))
            else:V,v=X[va],y[va];vids=va
            extras={}
            if 'groups' in z:
                extras.update(train_groups=z['groups'][tr],validation_groups=z['groups'][va])
                assert not set(extras['train_groups']) & set(extras['validation_groups'])
            for field in ['loads','source_sequence']:
                if field in z:
                    extras['train_'+field]=z[field][tr];extras['validation_'+field]=z[field][va]
            key=('pilot_' if pilot else '')+f'{name}_f{f}'
            path=R/'data'/(key+'.npz')
            np.savez_compressed(path,X=X[tr],y=y[tr],V=V,v=v,train_ids=tr,validation_ids=vids,**extras)
            d=dict(data_key=key,fold=f,seed=seed,pool_n=len(tr),validation_n=len(v),
                   train_classes=np.bincount(y[tr],minlength=k).tolist(),validation_classes=np.bincount(v,minlength=k).tolist(),
                   train_ids_sha256=hashlib.sha256(tr.tobytes()).hexdigest(),validation_ids_sha256=hashlib.sha256(vids.tobytes()).hexdigest(),
                   file_sha256=sha(path),**info)
            meta['splits'].append(d);splitmeta.append({'dataset':name,**d})
            if name in P['rare']['datasets'] and not pilot:
                for prev in P['rare']['prevalences']:
                    n=P['rare']['pool_size'];npositive=int(round(prev*n))
                    pos=train_all[y[train_all]==1];neg=train_all[y[train_all]==0]
                    assert len(pos)>=npositive and len(neg)>=n-npositive
                    rng=np.random.default_rng(seed+880)
                    ids=np.r_[rng.permutation(pos)[:npositive],rng.permutation(neg)[:n-npositive]];rng.shuffle(ids)
                    rkey=f'{name}_rare{int(prev*10000)}_f{f}'
                    np.savez_compressed(R/'data'/(rkey+'.npz'),X=X[ids],y=y[ids],V=V,v=v,train_ids=ids,validation_ids=vids)
                    rare.append(dict(dataset=name,key=rkey,fold=f,pool_n=n,faults=npositive,validation_n=len(v)))
        if name=='CWRU' and not pilot:
            for f,load in enumerate(np.unique(z['loads'])):
                seed=P['splits'][f];va=np.flatnonzero(z['loads']==load);train_all=np.flatnonzero(z['loads']!=load)
                tr=subset(train_all,y,P['pool_cap'],seed+10)
                key=f'CWRU_shift_f{f}'
                np.savez_compressed(R/'data'/(key+'.npz'),X=X[tr],y=y[tr],V=X[va],v=y[va],train_ids=tr,validation_ids=va,
                                    train_groups=z['groups'][tr],validation_groups=z['groups'][va],train_loads=z['loads'][tr],validation_loads=z['loads'][va])
                shift.append(dict(dataset=name,key=key,fold=f,held_out_load=int(load),pool_n=len(tr),validation_n=len(va)))
        metadata[name]=meta
        print(name,len(splits),'splits',flush=True)
    dest='pilot_datasets.json' if pilot else 'datasets.json'
    (R/'data'/dest).write_text(json.dumps(metadata,indent=2)+'\n')
    (R/'data'/('pilot_data_protocol.json' if pilot else 'data_protocol.json')).write_text(json.dumps(dict(splits=splitmeta,rare=rare,shift=shift),indent=2)+'\n')

if __name__=='__main__':
    import sys
    prepare('--pilot' in sys.argv)
