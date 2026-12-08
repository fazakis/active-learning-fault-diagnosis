from pathlib import Path
import math,csv,json,itertools,sys
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
D=Path(__file__).resolve().parents[2]
S=D/'generated'
S.mkdir(exist_ok=True)
def save(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
records = D/'replay/discovery' if '--replay' in sys.argv else O
runs=[]; seen=set(); g=defaultdict(dict);overlap={}
for d,n in itertools.product(('APS','AI4I'),(10,40)):
    pools=np.load(O/f'{d}-{n}.npy');Y=np.load(O/f'{d}-labels.npy')
    ids=np.unique(pools);overlap[d,n]=(len(ids),int(sum(Y[ids])))
    assert pools.shape==(25,2000) and all(len(set(ids))==2000 for ids in pools)
    if d=='APS':assert len(ids)==50000
    for fold,pool in enumerate(pools):
        y=Y[pool]
        assert sum(y)==n
        subjects={}
        for r in json.loads((records/f'{d}-{n}-{fold}.json').read_text()):
            i,m=r['initial'],r['method'];sel=r.pop('selected')
            key=(d,n,fold,i,m)
            assert key not in seen and (r['dataset'],r['faults'],r['pool'],r['seed'])==(d,n,fold,7919+fold)
            seen.add(key)
            assert len(sel)==len(set(sel)) and min(sel)>=0 and max(sel)<2000
            initial=tuple(sel[:i])
            assert subjects.setdefault(i,initial)==initial
            h=np.flatnonzero(y[sel]);first=int(h[0])+1 if len(h) else None
            end=min(400,i+40*max(0,math.ceil((first-i)/40))) if first else None
            assert (first,end,len(sel))==(r['first'],r['end'],r['end'] or 400)
            g[d,n,i,m][fold]=end or 401
            runs.append(r)
assert len(runs)==2800 and len(g)==112
rows=[]
for (d,n,i,m),a in g.items():
    if m=='random':continue
    b=g[d,n,i,'random']
    assert len(a)==25 and a.keys()==b.keys()
    for e in [i+40,400]:
        win=sum(x<=e<b[k] for k,x in a.items());loss=sum(b[k]<=e<x for k,x in a.items())
        discord=win+loss
        raw=1 if discord==0 else binomtest(win,discord).pvalue
        check=min(1,sum(math.comb(discord,j) for j in range(min(win,loss)+1))*2/2**discord)
        assert abs(raw-check)<1e-12
        rows.append(dict(dataset=d,prevalence=n/2000,initial=i,method=m,endpoint=e,method_discoveries=sum(x<=e for x in a.values()),random_discoveries=sum(x<=e for x in b.values()),method_only=win,random_only=loss,p_raw=raw))
assert len(rows)==208
adj=0
for j,r in enumerate(sorted(rows,key=lambda x:x['p_raw'])):
    adj=max(adj,min(1,(208-j)*r['p_raw']));r['p_holm']=adj
save(S/'replication_discovery.csv',runs);save(S/'replication_paired.csv',rows)
print('overlap',overlap,'pass',sum(r['p_holm']<=.05 for r in rows))
for r in rows:
    if r['dataset']=='APS' and r['prevalence']==.005 and r['initial']==5 and r['method']=='coreset':print(r)
names={'entropy':'Entropy','margin':'Margin','cost_disagreement':'Cost-D','coreset':'CoreSet','bemps_mse':'CoreMSE','typiclust':'TypiClust','discriminative_al':'DAL','falcun':'FALCUN','uherding':'UHerding','margin_coreset':'Margin--CoreSet','gain_herding':'Gain--Herding','gain_coreset':'Gain--CoreSet','gain_component':'Gain-only'}
lines=[]
for d in ['APS','AI4I']:
    for final in [False,True]:
        lines += [r'\begin{table}[!htbp]\centering\small',r'\caption{'+d+' replication, '+('400 paid labels' if final else 'first completed batch')+r'. Cells give method-only:Random-only discoveries and the Holm-adjusted $p$-value.}',r'\begin{tabular}{lrrrr}\toprule Rule & 0.5\%, 5 & 0.5\%, 20 & 2\%, 5 & 2\%, 20 \\\midrule']
        for m,name in names.items():
            rr=sorted([r for r in rows if r['dataset']==d and r['method']==m and (r['endpoint']==400)==final],key=lambda r:(r['prevalence'],r['initial']))
            lines.append(' & '.join([name]+[f"{r['method_only']}:{r['random_only']} ({r['p_holm']:.3g})" for r in rr])+r' \\')
        lines += [r'\bottomrule\end{tabular}\end{table}']
(S/'replication_tables.tex').write_text('\n'.join(lines)+'\n')
old=list(csv.DictReader((D/'results/rare_discovery.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(7.1,4.35),sharey=True,sharex=True)
for row,d in enumerate(['APS','AI4I']):
    for j,title in enumerate(['Original: 5 pools × 5 seeds','Replication: 25 pools × 1 seed']):
        ax=axes[row,j]
        for m,name,col,ls in [('coreset','CoreSet','#00577f','-'),('random','Random','#9a3e18','--')]:
            v=list(g[d,10,5,m].values()) if j else [int(float(r['first_fault_batch_end'])) if r['first_fault_batch_end'] else 401 for r in old if r['dataset']==d and float(r['prevalence'])==.005 and float(r['initial_size'])==5 and r['method']==m]
            assert len(v)==25
            x=[0,5,*range(45,400,40),400]
            ax.step(x,[sum(u<=k for u in v)*4 for k in x],where='post',label=name,c=col,ls=ls,lw=1.8)
        ax.set(xlim=(0,405),ylim=(-2,104),xticks=[0,45,165,285,400])
        ax.grid(axis='y',alpha=.2)
        if row==0:ax.set_title(title,fontsize=11)
        if row==1:ax.set_xlabel('Paid labels')
        if j==0:ax.set_ylabel(d+' discoveries (%)')
        if row==0 and j==1:ax.legend(loc='lower right',frameon=False)
fig.tight_layout();fig.savefig(S/'discovery_curve.pdf');plt.close(fig)
