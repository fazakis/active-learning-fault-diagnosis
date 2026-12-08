"""Paired source-unit bootstrap, conditional on the fitted models.

Every occurrence of one source group receives the same bootstrap weight across
all overlapping holdouts, seeds, methods and checkpoints. Rows/windows and
overlapping split-seed cells are never treated as independent replications.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]
B=1000

def macro(conf):
    diag=np.diagonal(conf,axis1=-2,axis2=-1)
    den=conf.sum(-1)+conf.sum(-2)
    return np.divide(2*diag,den,out=np.zeros_like(diag,dtype=float),where=den>0).mean(-1)

def main():
    t=pd.read_csv(R/'trajectories.csv');t=t[(t.module=='main')&(t.method!='full_reference')]
    metadata=json.loads((R/'results/datasets.json').read_text());out=[];coverage=[]
    for name,meta in metadata.items():
        files={s['fold']:np.load(R/'data'/(s['data_key']+'.npz')) for s in meta['splits']}
        if any('validation_groups' not in d for d in files.values()):
            coverage.append(dict(dataset=name,status='No defensible independent source-group identifiers; no source-unit interval reported.'))
            continue
        units=sorted({str(g) for d in files.values() for g in d['validation_groups']})
        if len(units)<6:
            coverage.append(dict(dataset=name,status='Fewer than six held-out source groups; interval not reported.',units=len(units)))
            continue
        lookup={g:i for i,g in enumerate(units)}
        rng=np.random.default_rng(8911+sum(name.encode()))
        weights=rng.multinomial(len(units),np.ones(len(units))/len(units),size=B)
        boot={}
        local=t[t.dataset==name]
        for (family,method),runs in local.groupby(['family','method']):
            accum=np.zeros(B);valid=np.zeros(B)
            for _,run in runs.iterrows():
                d=files[int(run.fold)];g=d['validation_groups'].astype(str);target=d['v'];k=meta['n_classes']
                z=np.load(R/'replay'/(run.id+'_predictions.npz'))
                pred=z['probabilities'].argmax(-1);counts=z['annotations'];seen=np.unique(g)
                cm=np.zeros((len(seen),len(counts),k,k),dtype=float)
                for gi,unit in enumerate(seen):
                    sel=g==unit
                    for step,p in enumerate(pred):
                        cm[gi,step]=np.bincount(target[sel]*k+p[sel],minlength=k*k).reshape(k,k)
                w=weights[:,[lookup[q] for q in seen]]
                boot_cm=(w@cm.reshape(len(seen),-1)).reshape(B,len(counts),k,k)
                f1=macro(boot_cm)
                aulc=np.trapezoid(f1,counts,axis=1)/(counts[-1]-counts[0])
                ok=boot_cm[:,0].sum((1,2))>0
                accum[ok]+=aulc[ok];valid[ok]+=1
            boot[(family,method)]=np.divide(accum,valid,out=np.full(B,np.nan),where=valid>0)
        for (family,method),values in boot.items():
            delta=values-boot[(family,'random')];delta=delta[np.isfinite(delta)]
            own=local[(local.family==family)&(local.method==method)].aulc.mean()
            base=local[(local.family==family)&(local.method=='random')].aulc.mean()
            out.append(dict(dataset=name,family=family,method=method,paired_mean_delta_aulc=own-base,
                ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),
                units=len(units),bootstrap_replicates=len(delta),unit=meta.get('group_unit','source group'),
                scope='Source-group resampling conditional on fitted models; not a training-refit or new-machine confidence interval.'))
        coverage.append(dict(dataset=name,status='Source-group interval computed, with all repeated appearances weighted together.',units=len(units),unit=meta.get('group_unit','source group')))
        print(name,len(units),'units',flush=True)
    pd.DataFrame(out,columns=['dataset','family','method','paired_mean_delta_aulc','ci_low','ci_high','units','bootstrap_replicates','unit','scope']).to_csv(R/'group_uncertainty.csv',index=False)
    (R/'group_uncertainty_coverage.json').write_text(json.dumps(dict(coverage=coverage,bootstrap_replicates=B,
         interpretation='Unadjusted pointwise95% intervals; source-proxy groups retain their documented limitations. Population-level causal claims are not inferred.'),indent=2))

if __name__=='__main__':main()
