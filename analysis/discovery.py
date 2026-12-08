from collections import defaultdict, Counter
from pathlib import Path
from statistics import median, NormalDist
import csv, hashlib, json, math

out = Path(__file__).resolve().parents[1]/'generated'
data = (Path(__file__).resolve().parents[1]/'results')
names = dict(random='Random', entropy='Entropy', margin='Margin', cost_disagreement='Cost-D',
             coreset='CoreSet', bemps_mse='CoreMSE$^{a}$', typiclust='TypiClust',
             discriminative_al='DAL', falcun='FALCUN', uherding='UHerding$^{c}$',
             margin_coreset='Margin--CoreSet', gain_herding='Gain--Herding',
             gain_coreset='Gain--CoreSet', gain_component='Gain-only')

def interval(successes, n):
    p = successes/n
    z = NormalDist().inv_cdf(.975)
    center = (p + z*z/(2*n))/(1+z*z/n)
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return (max(0,center-radius) if successes else 0, min(1,center+radius) if successes<n else 1)

groups = defaultdict(list)
seen = set()
with (data/'rare_discovery.csv').open() as f:
    for row in csv.DictReader(f):
        assert row['id'] not in seen
        seen.add(row['id'])
        init = int(float(row['initial_size']))
        first = int(float(row['first_fault_annotation'])) if row['first_fault_annotation'] else None
        end = int(float(row['first_fault_batch_end'])) if row['first_fault_batch_end'] else None
        assert int(row['censor_at']) == 400
        assert (end is None) == (row['discovery_censored']=='True') == (first is None)
        if first is not None:
            assert 1 <= first <= end
            assert end == min(400, init + 40*max(0,math.ceil((first-init)/40)))
        groups[row['dataset'],float(row['prevalence']), init,row['method']].append((int(row['fold']),int(row['seed']),first,end))
assert len(seen)==2800 and len(groups)==112
summary=[]
display={}
for (dataset,prev,init,m),runs in sorted(groups.items()):
    n=len(runs)
    assert n==len({(f,s) for f,s,*_ in runs})==25
    assert set(Counter(r[0] for r in runs).values())=={5}
    pos=[p for _,_,p,e in runs if e is not None]
    ends=[e for _,_,_,e in runs if e is not None]
    k=len(pos)
    lo,hi=interval(k,n)
    display[dataset,prev,init,m]=f'{100*k/n:.0f} [{100*lo:.1f}, {100*hi:.1f}]'
    row=dict(dataset=dataset,prevalence=prev,initial_labels=init,method=m,runs=n,
             discoveries_by_400=k,censored_at_400=n-k,discovery_rate=k/n,
             wilson95_low=lo,wilson95_high=hi,found_at_initialization=ends.count(init),
             found_by_first_batch=sum(e<=init+40 for e in ends),first_batch_endpoint=init+40,
             median_position_among_discoveries=median(pos) if pos else '',
             median_endpoint_among_discoveries=median(ends) if ends else '')
    for fold in range(5):
        row[f'discovered_out_of_5_pool_{fold}']=sum(f==fold and e is not None for f,s,p,e in runs)
    summary.append(row)

with (out/'discovery.csv').open('w') as f:
    w=csv.DictWriter(f,summary[0]);w.writeheader();w.writerows(summary)
table = [r'\begin{table*}[t]',r'\caption{Runs that discovered at least one fault by 400 paid labels, starting with five labels. Entries are percentages with pointwise 95\% Wilson confidence intervals in brackets.}\label{tab:rare}',
         r'\centering\small\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lrrrr}\toprule',
         r'Method & APS 0.5\% & APS 2\% & AI4I 0.5\% & AI4I 2\% \\', r'\midrule']
for m,label in names.items():
    table.append(' & '.join([label]+[display[d,p,5,m] for d in ('APS','AI4I') for p in (.005,.02)])+r' \\')
table.extend([r'\bottomrule\end{tabular}',
              r'\par\smallskip\begin{minipage}{\textwidth}\footnotesize Each cell includes all 25 runs (five acquisition seeds on each of five pools), including runs with no discovery. Gain-only is the component control; the other 13 rows are named query methods.\end{minipage}',r'\end{table*}'])
(out/'rare.tex').write_text('\n'.join(table)+'\n')
print('\n'.join(table[6:10]))
