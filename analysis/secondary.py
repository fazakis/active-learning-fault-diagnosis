"""Reanalyse archived results. Run in this directory; no models are fitted."""
from pathlib import Path
from statistics import mean, stdev, median
from itertools import product
from collections import defaultdict, Counter
import csv, json
D=(Path(__file__).resolve().parents[1]/'results')
O=Path(__file__).resolve().parents[1]/'generated'
def read(n):
    with (D/(n+'.csv')).open() as f:
        yield from csv.DictReader(f)
def save(n,rows):
    with (O/(n+'.csv')).open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def table(caption,headers,rows):
    line=lambda row:' & '.join(row)+r' \\'
    return '\n'.join([r'\begin{table}[!htbp]',r'\centering\small\caption{'+caption+'}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\toprule',line(headers),r'\midrule',*map(line,rows),r'\bottomrule\end{tabular}\end{table}'])+'\n'
methods=json.loads((D/'protocol.json').read_text())['methods']
names=dict(zip(methods,'Random|Entropy|Margin|QBC/JS|Cost-D|CoreSet|CoreMSE|CoreLog|TypiClust|ProbCover|MaxHerding|DAL|Density-weighted|CAL|FALCUN|McPAL|BADGE|BatchBALD|ALCE|UHerding|Margin--CoreSet|Gain--Herding|Gain--CoreSet'.split('|'),strict=True))
names['gain_component']='Gain-only'
groups={'ID':['PADERBORN','UORED','MIMII'],'Test':['CWRU','BRITO','MCC5'],'Cond.':['HYDRAULIC','KAIST','PMSM_STATOR','SEU'],'Group':['HUST','DIESEL60dB'],'Block':['PMSM'],'Row':['AI4I'],'Official':['APS']}
dn={'DIESEL60dB':'Diesel','PMSM_STATOR':'Stator','PADERBORN':'Paderborn','HYDRAULIC':'Hydraulic','BRITO':'Brito'}
scores=defaultdict(dict);ref={};rare=defaultdict(dict)
for r in read('trajectories'):
    f,d,m=r['family'],r['dataset'],r['method']; key=(int(r['fold']),int(r['seed']))
    if r['module']=='main':
        if m=='full_reference':
            assert (d,f,key) not in ref
            ref[d,f,key]=float(r['final_macro_f1'])
        else:
            assert key not in scores[f,d,m]
            scores[f,d,m][key]=float(r['aulc'])
    elif r['module']=='rare':
        k=d,float(r['prevalence']),int(float(r['initial_size'])),m
        assert key not in rare[k] and r['censor_at']=='400'
        rare[k][key]=int(float(r['first_fault_batch_end'])) if r['first_fault_batch_end'] else 401
assert len(ref)==670 and len(rare)==112
for r in read('targets'):
    if r['module']=='main' and r['reference_macro_f1']:
        assert abs(float(r['reference_macro_f1'])-ref[r['dataset'],r['family'],(int(r['fold']),int(r['seed']))])<1e-12
ranks={(r['family'],r['method']):json.loads(r['dataset_ranks']) for r in read('friedman_rankings')}
ds=sorted(d for members in groups.values() for d in members)
assert len(set(ds))==len(ds)==15
rows=[];refs=[]
for d in ds:
    row=[dn.get(d,d)]
    for f in ('RF','LR'):
        vals=[v for (dd,ff,k),v in ref.items() if (dd,ff)==(d,f)]
        if f=='RF': row.append(str(len(vals)))
        row.append(f'{mean(vals):.3f} ({stdev(vals):.3f})')
        refs.append(dict(dataset=d,classifier=f,runs=len(vals),mean_macro_f1=mean(vals),sd=stdev(vals)))
    rows.append(row)
save('full_pool',refs)
supp=table('Held-out Macro-F1 after labelling the entire retained training pool. Parentheses give the sample standard deviation over split--seed fits.', ['Corpus','Fits per classifier','RF','LR'],rows)
rankrows=[];bay=[];baytables=''
for f in ('RF','LR'):
    rows=[];brows=[]
    for m in names:
        if (f,m) in ranks:
            per=ranks[f,m]
            av=[mean(per[d] for d in v) for v in groups.values()]
            rows.append([names[m]]+[f'{v:.2f}' for v in av])
            rankrows.append(dict(classifier=f,method=m,**dict(zip(groups,av))))
        if m=='random' or (f,m) not in ranks and m!='gain_component': continue
        deltas=[]
        for d in ds:
            v=scores[f,d,m]; random=scores[f,d,'random']
            assert v.keys()==random.keys()
            deltas.append(mean(x-random[k] for k,x in v.items()))
        for eps in (.005,.01,.02):
            counts=[sum(x < -eps for x in deltas),sum(abs(x)<=eps for x in deltas),sum(x>eps for x in deltas)]
            probs=[(c+.5)/16.5 for c in counts]
            bay.append(dict(classifier=f,method=m,margin=eps,loss=counts[0],near=counts[1],win=counts[2],p_loss=probs[0],p_near=probs[1],p_win=probs[2]))
            if eps==.01: brows.append([names[m]]+list(map(str,counts))+[f'{p:.3f}' for p in probs])
    supp+=table(f'{f} mean ranks within each holdout type. Lower ranks indicate higher corpus-mean AULC.', ['Rule',*groups],rows)
    baytables+=table(f'{f} paired comparisons with Random on 15 corpora. Counts and predictive probabilities use a practical margin of 0.01 Macro-F1 AULC.', ['Rule','Loss','Near','Win',r'$P_{-}$',r'$P_0$',r'$P_{+}$'],brows)
save('holdout_ranks',rankrows);save('bayesian_vs_random',bay)
rareout=[];signs=list(product((-1,1),repeat=5))
for (d,p,i,m),v in sorted(rare.items()):
    if m=='random':continue
    a=rare[d,p,i,'random']
    assert v.keys()==a.keys() and len(v)==25
    for end in (i+40,400):
        diff={k:int(x<=end)-int(a[k]<=end) for k,x in v.items()}
        pools=[sum(x for (fold,s),x in diff.items() if fold==j) for j in range(5)]
        assert all(sum(fold==j for fold,s in v)==5 for j in range(5))
        raw=sum(abs(sum(x*y for x,y in zip(sig,pools)))>=abs(sum(pools)) for sig in signs)/32
        rareout.append(dict(dataset=d,prevalence=p,initial=i,method=m,endpoint=end,method_only=sum(x==1 for x in diff.values()),random_only=sum(x==-1 for x in diff.values()),rate_difference=sum(pools)/25,p_raw=raw))
assert len(rareout)==208
adj=0
for j,row in enumerate(sorted(rareout,key=lambda r:r['p_raw'])):
    adj=max(adj,min(1,(len(rareout)-j)*row['p_raw']));row['p_holm']=adj
save('rare_paired',rareout)
def raretables():
    out=''
    for d in ['APS','AI4I']:
        for early in [True,False]:
            rows=[]
            for m,name in names.items():
                subset=[r for r in rareout if r['method']==m and r['dataset']==d and (r['endpoint']!=400)==early]
                if not subset:continue
                rows.append([name]+[f"{r['method_only']}:{r['random_only']} ({r['p_raw']:.3f})" for r in sorted(subset,key=lambda r:(r['prevalence'],r['initial']))])
            out+=table(f'{d} paired discoveries by '+('the first batch endpoint' if early else '400 labels')+'. Cells give method-only:Random-only counts and the unadjusted pool-level test probability.', ['Rule',r'0.5\%, 5',r'0.5\%, 20',r'2\%, 5',r'2\%, 20'],rows)
    return out
(O/'secondary_tables.tex').write_text(supp+baytables+raretables())
for f in ['RF','LR']:
    print(f,'best by group',[(g,min((r[g],r['method']) for r in rankrows if r['classifier']==f)) for g in groups])
print([r for r in bay if r['method']=='falcun' and r['margin']==.01])
print([r for r in rareout if r['dataset']=='APS' and r['method']=='coreset' and r['initial']==5 and r['prevalence']==.005])
print([r for r in refs if r['dataset'] in ('SEU','APS')])
