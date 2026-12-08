"""Fixed final analysis: all supported cells, no significance-based filtering."""
from pathlib import Path
import collections,hashlib,itertools,json,math
import numpy as np
import pandas as pd
from scipy.stats import rankdata,friedmanchisquare

R=Path(__file__).resolve().parents[1]
P=json.loads((R/'protocol.json').read_text())

def holm(values):
    values=np.asarray(values,float);order=np.argsort(values,kind='stable')
    out=np.empty(len(values));out[order]=np.minimum(1,np.maximum.accumulate(values[order]*(len(values)-np.arange(len(values)))))
    return out

def signed_rank_exact(d):
    d=np.asarray(d,float);d=d[d!=0];n=len(d)
    if not n:return 1.,0,0.
    ranks=np.rint(2*rankdata(abs(d),method='average')).astype(int)
    counts=np.array([1],dtype=np.int64)
    for rank in ranks:
        new=np.zeros(len(counts)+rank,dtype=np.int64)
        new[:len(counts)]+=counts;new[rank:]+=counts;counts=new
    total=ranks.sum();observed=ranks[d>0].sum()
    extreme=np.abs(2*np.arange(len(counts))-total)>=abs(2*observed-total)
    return float(counts[extreme].sum()/2**n),n,float(min(observed,total-observed)/2)

def omnibus(matrix,rng,permutations=20000):
    n,k=matrix.shape
    ranked=np.vstack([rankdata(-row,method='average') for row in matrix])
    expected=n*(k+1)/2
    statistic=np.square(ranked.sum(0)-expected).sum()
    exceed=0
    # Null shuffles method labels within each independent dataset, retaining ties.
    for _ in range(permutations):
        rr=np.array([rng.permutation(row) for row in ranked])
        exceed+=np.square(rr.sum(0)-expected).sum()>=statistic-1e-12
    res=friedmanchisquare(*matrix.T)
    return ranked,dict(friedman_chi_square=float(res.statistic),asymptotic_p=float(res.pvalue),
                       permutation_p=(1+exceed)/(1+permutations),permutations=permutations)

def main():
    design=json.loads((R/'design.json').read_text());jobs=design['jobs'];results=[];checkpoints=[];audit=[];warning_rows=[]
    for j in jobs:
        path=R/'replay'/(j['id']+'.json');assert path.exists(),j['id']
        x=json.loads(path.read_text());assert x['status']=='completed'
        assert all(x[k]==j[k] for k in ['id','module','dataset','family','fold','seed','method','data_key'])
        rows=x['rows'];assert len(rows)==j['expected_checkpoints']
        assert all(np.isfinite(row['macro_f1']) and 0<=row['macro_f1']<=1 for row in rows)
        assert len(set(x['selected_final_indices']))==len(x['selected_final_indices'])
        assert len(x['selected_final_indices'])==rows[-1]['annotations']
        previous=set(x['initial_indices'])
        for acq in x['acquisitions']:
            selected=acq['selected_pool_indices'];candidates=acq['candidate_indices']
            assert not previous.intersection(selected)
            assert set(selected).issubset(candidates)
            assert len(selected)==len(set(selected))==acq['to_annotations']-acq['from_annotations']
            previous.update(selected)
        if j['method']!='full_reference':
            value=np.trapezoid([q['macro_f1'] for q in rows],[q['budget'] for q in rows])/(rows[-1]['budget']-rows[0]['budget'])
            assert abs(value-x['aulc'])<1e-12
        base={k:x.get(k) for k in ['id','module','dataset','family','fold','seed','method','data_key','scenario','prevalence','initial_size','runtime_seconds','fit_seconds','acquisition_seconds','peak_rss_mib','aulc','cost_aulc','first_fault_annotation','first_fault_batch_end','discovery_censored','censor_at']}
        base.update(initial_faults=sum(x['initial_class_counts'][1:]),final_macro_f1=rows[-1]['macro_f1'],final_mcc=rows[-1]['mcc'],final_fault_recall=rows[-1]['fault_recall'],final_pr_auc=rows[-1]['pr_auc'],final_cost_per1000=rows[-1]['cost_per1000'],pool_n=rows[-1]['pool_n'],validation_n=rows[-1]['validation_n'],checkpoints=len(rows))
        results.append(base)
        for name,count in x.get('warnings',{}).items():
            if count:warning_rows.append(dict(id=j['id'],dataset=j['dataset'],family=j['family'],method=j['method'],stage='classifier_fit',warning=name,count=count))
        for acq in x['acquisitions']:
            for name,count in acq.get('acquisition_warning_counts',{}).items():
                if count:warning_rows.append(dict(id=j['id'],dataset=j['dataset'],family=j['family'],method=j['method'],stage='acquisition',warning=name,count=count))
        for index,row in enumerate(rows):
            checkpoints.append({**{k:base[k] for k in ['id','module','dataset','family','fold','seed','method','scenario','prevalence','initial_size']},'step':index,**{k:v for k,v in row.items() if not isinstance(v,(list,dict))}})
    t=pd.DataFrame(results);c=pd.DataFrame(checkpoints)
    pd.DataFrame(warning_rows,columns=['id','dataset','family','method','stage','warning','count']).to_csv(R/'warnings.csv',index=False)
    assert len(t)==design['expected_trajectories'] and len(c)==design['expected_checkpoints']
    t.to_csv(R/'trajectories.csv',index=False);c.to_csv(R/'checkpoints.csv',index=False)
    groups=['module','dataset','family','method','scenario','prevalence','initial_size']
    metrics=['aulc','cost_aulc','final_macro_f1','final_mcc','final_fault_recall','final_pr_auc','final_cost_per1000','runtime_seconds','peak_rss_mib']
    summary=t.groupby(groups,dropna=False)[metrics].agg(['mean','std','count']);summary.columns=['_'.join(col) for col in summary.columns];summary.reset_index().to_csv(R/'summary.csv',index=False)
    pairkeys=['module','dataset','family','fold','seed','scenario','prevalence','initial_size']
    random=t[t.method=='random'][pairkeys+['aulc','final_macro_f1','final_mcc','final_cost_per1000','runtime_seconds']]
    pairs=t[t.method!='full_reference'].merge(random,on=pairkeys,suffixes=('','_random'),validate='many_to_one')
    for metric in ['aulc','final_macro_f1','final_mcc','final_cost_per1000','runtime_seconds']:
        pairs['delta_'+metric]=pairs[metric]-pairs[metric+'_random']
    pairs.to_csv(R/'paired_vs_random.csv',index=False)
    # Full-pool reference is diagnostic, never an active-learning acquisition method.
    refs=t[t.method=='full_reference'][['module','dataset','family','fold','seed','final_macro_f1']]
    target_rows=[]
    for j in jobs:
        if j['method']=='full_reference' or j['module'] not in ['main','shift']:continue
        x=json.loads((R/'replay'/(j['id']+'.json')).read_text())
        ref=refs[(refs.module==j['module'])&(refs.dataset==j['dataset'])&(refs.family==j['family'])&(refs.fold==j['fold'])&(refs.seed==j['seed'])].iloc[0].final_macro_f1
        hit=next((q for q in x['rows'] if ref>0 and q['macro_f1']>=.9*ref),None)
        target_rows.append(dict(id=j['id'],module=j['module'],dataset=j['dataset'],family=j['family'],fold=j['fold'],seed=j['seed'],method=j['method'],reference_macro_f1=ref,target=.9*ref,target_defined=ref>0,attained=hit is not None,annotations=None if hit is None else hit['annotations'],fraction=None if hit is None else hit['budget']))
    pd.DataFrame(target_rows).to_csv(R/'targets.csv',index=False)
    t[t.module=='rare'].to_csv(R/'rare_discovery.csv',index=False)
    robust=t[t.module=='robustness'].merge(t[t.module=='main'][['dataset','family','fold','seed','method','aulc','final_macro_f1']],on=['dataset','family','fold','seed','method'],suffixes=('','_clean'),validate='many_to_one')
    robust['delta_aulc']=robust.aulc-robust.aulc_clean;robust.to_csv(R/'robustness_paired.csv',index=False)
    main=t[(t.module=='main')&(t.method!='full_reference')]
    cells=main.groupby(['dataset','family','method']).aulc.mean().unstack('method')
    ranked_rows=[];omni=[];tests=[];cross=[];rng=np.random.default_rng(55109)
    for family in P['families']:
        table=cells.xs(family,level='family')
        common=[m for m in P['methods'] if m in table and table[m].notna().all()]
        ranked,info=omnibus(table[common].to_numpy(),rng)
        for i,m in enumerate(common):
            ranked_rows.append(dict(family=family,method=m,datasets=len(table),mean_rank=ranked[:,i].mean(),median_rank=np.median(ranked[:,i]),dataset_ranks=json.dumps(dict(zip(table.index,ranked[:,i])))))
        omni.append(dict(family=family,datasets=len(table),methods=len(common),**info))
        # Include the gain-only ablation in the pairwise family, not the named-method ranking.
        test_methods=common+['gain_component']
        for a,b in itertools.combinations(test_methods,2):
            d=(table[a]-table[b]).to_numpy();p,n,w=signed_rank_exact(d)
            boots=np.median(d[rng.integers(0,len(d),size=(5000,len(d)))],axis=1)
            tests.append(dict(family=family,method_a=a,method_b=b,datasets=len(d),nonzero_datasets=n,
                wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),median_delta_aulc=float(np.median(d)),mean_delta_aulc=float(d.mean()),
                median_delta_ci_low=float(np.quantile(boots,.025)),median_delta_ci_high=float(np.quantile(boots,.975)),
                signed_rank_statistic=w,p_raw=p,includes_ablation='gain_component' in [a,b]))
        for m in common+['gain_component']:
            d=(table[m]-table['random']).to_numpy();boots=np.median(d[rng.integers(0,len(d),size=(5000,len(d)))],axis=1)
            cross.append(dict(family=family,method=m,datasets=len(d),median_delta_aulc=float(np.median(d)),mean_delta_aulc=float(d.mean()),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975)),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum())))
    ranks=pd.DataFrame(ranked_rows).sort_values(['family','mean_rank','method']);ranks.to_csv(R/'friedman_rankings.csv',index=False)
    o=pd.DataFrame(omni);o['p_holm']=holm(o.permutation_p);o['significant_05']=o.p_holm<=.05;o.to_csv(R/'friedman_omnibus.csv',index=False)
    tests=pd.DataFrame(tests);tests['p_holm']=holm(tests.p_raw);tests['significant_05']=tests.p_holm<=.05;tests.to_csv(R/'significance_pairwise.csv',index=False)
    pd.DataFrame(cross).to_csv(R/'dataset_effects.csv',index=False)
    # Prespecified descriptive sensitivity: remove the two synthetic corpora.
    # This neither substitutes for the 15-corpus analysis nor adds another test family.
    real_ranks=[];real_effects=[]
    for family in P['families']:
        table=cells.xs(family,level='family').drop(index=['AI4I','DIESEL60dB'])
        assert len(table)==13
        common=[m for m in P['methods'] if m in table and table[m].notna().all()]
        ranked=np.vstack([rankdata(-row,method='average') for row in table[common].to_numpy()])
        for i,m in enumerate(common):
            real_ranks.append(dict(family=family,method=m,datasets=13,mean_rank=ranked[:,i].mean(),median_rank=np.median(ranked[:,i])))
        for m in common+['gain_component']:
            d=(table[m]-table['random']).to_numpy()
            real_effects.append(dict(family=family,method=m,datasets=13,mean_delta_aulc=float(d.mean()),median_delta_aulc=float(np.median(d)),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum())))
    pd.DataFrame(real_ranks).sort_values(['family','mean_rank','method']).to_csv(R/'real_only_rankings.csv',index=False)
    pd.DataFrame(real_effects).to_csv(R/'real_only_effects.csv',index=False)
    # Component controls use identical candidate/batch geometry; gain has no CoreMSE clustering.
    parents={'margin_coreset':['margin','coreset'],'gain_herding':['bemps_mse','uherding','gain_component'],'gain_coreset':['bemps_mse','coreset','gain_component']}
    parent_rows=[]
    for combo,components in parents.items():
        for parent in components:
            a=t[t.method==combo];b=t[t.method==parent]
            merged=a.merge(b,on=pairkeys,suffixes=('_combination','_parent'),validate='one_to_one')
            for _,row in merged.iterrows():
                parent_rows.append({**{k:row[k] for k in pairkeys},'combination':combo,'parent':parent,'delta_aulc':row.aulc_combination-row.aulc_parent,'delta_final_macro_f1':row.final_macro_f1_combination-row.final_macro_f1_parent})
    pd.DataFrame(parent_rows).to_csv(R/'combination_parent_pairs.csv',index=False)
    audit=dict(passed=True,trajectories=len(t),checkpoints=len(c),datasets=main.dataset.nunique(),named_methods=len(P['methods']),
               classifiers=P['families'],all_supported_jobs_completed=True,friedman_main_method_counts=o[['family','methods']].to_dict('records'),
               pairwise_tests=len(tests),significant_pairwise=int(tests.significant_05.sum()),
               statistical_unit='Independent source corpus, averaging paired splits/seeds within corpus',
               confidence_intervals='Unadjusted95% bootstrap median paired difference across15corpora; not simultaneous intervals or new-machine guarantees.',
               all_pairwise_holm_family='All common named-method pairs and all gain-component control pairs across both classifier families, no significance gate.')
    (R/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
