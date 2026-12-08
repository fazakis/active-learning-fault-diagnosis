from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean, median
import csv, json
D=(Path(__file__).resolve().parents[1]/'results')
B=Path(__file__).resolve().parents[1]/'generated'
def rows(name):
    with (D/name).open() as f: return list(csv.DictReader(f))
def ranks(values):
    ordered=sorted(values)
    return [mean(i for i,v in enumerate(ordered,1) if v==x) for x in values]
def signed(d):
    d=[v for v in d if v]
    rs=[int(2*x) for x in ranks(list(map(abs,d)))]
    counts=Counter({0:1})
    for r in rs: counts.update({k+r:n for k,n in counts.items()})
    total=sum(rs); obs=sum(r for r,v in zip(rs,d) if v>0)
    return sum(n for k,n in counts.items() if abs(2*k-total)>=abs(2*obs-total))/2**len(d)
pool=defaultdict(dict)
for r in rows('trajectories.csv'):
    if r['module']=='main' and r['scenario']=='clean' and r['method']!='full_reference':
        pool[r['family'],r['method'],r['dataset']][r['fold'],r['seed']]=float(r['aulc'])
pairs=rows('significance_pairwise.csv')
comparators={'margin_coreset':['random','margin','coreset'],'gain_herding':['random','bemps_mse','uherding','gain_component'],'gain_coreset':['random','bemps_mse','coreset','gain_component']}
data=sorted({k[2] for k in pool})
result=[]
for fam in ['RF','LR']:
    for m,cs in comparators.items():
        for c in cs:
            delta=[]
            for ds in data:
                a,b=pool[fam,m,ds],pool[fam,c,ds]
                assert a.keys()==b.keys()
                delta.append(mean(a[k]-b[k] for k in a))
            raw=signed(delta)
            old,=[r for r in pairs if r['family']==fam and {r['method_a'],r['method_b']}=={m,c}]
            assert abs(float(old['p_raw'])-raw)<1e-12
            result.append(dict(classifier=fam,combination=m,comparator=c,wins=sum(x>0 for x in delta),median_delta=median(delta),p_raw=raw,global_holm=float(old['p_holm'])))
adj=0
for i,r in enumerate(sorted(result,key=lambda x:x['p_raw'])):
    adj=min(1,max(adj,r['p_raw']*(len(result)-i)));r['rq5_holm']=adj
assert len(result)==22
with (B/'rq5.csv').open('w') as f:
    w=csv.DictWriter(f,result[0]);w.writeheader();w.writerows(result)
for r in result:
    if r['rq5_holm']<.05:print(r)
rankings=rows('friedman_rankings.csv')
out=[]
for fam in ['RF','LR']:
    methods=[r['method'] for r in rankings if r['family']==fam]
    rs={ds:ranks([-mean(pool[fam,m,ds].values()) for m in methods]) for ds in data}
    for i,m in enumerate(methods):
        allrank=mean(x[i] for x in rs.values())
        assert abs(allrank-float(next(r['mean_rank'] for r in rankings if r['family']==fam and r['method']==m)))<1e-10
        out.append(dict(classifier=fam,method=m,all15=allrank,without_seu=mean(x[i] for d,x in rs.items() if d!='SEU')))
    print(fam, sorted((r['without_seu'],r['method']) for r in out if r['classifier']==fam)[:5])
with (B/'without_seu.csv').open('w') as f:
    w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
