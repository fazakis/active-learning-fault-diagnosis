"""Insert the measured results into the narrative summary and corpus descriptions."""
from pathlib import Path
import json
import pandas as pd

root = Path(__file__).resolve().parents[1]
folder = root/'analysis/definitions'
out = root/'generated'
def data(name):
    return pd.read_csv(root/'results'/f'{name}.csv')

for name in ['T2','S0']:
    (out/f'{name}.tex').write_text((folder/f'{name}.tex').read_text())
meta = json.loads((root/'results/datasets.json').read_text())
text = (folder/'T1.tex').read_text()
for record in meta.values():
    counts = f"{record['rows']:,} & {record['n_features']} & {record['n_classes']} & {len(record['splits'])}"
    text = text.replace('{counts}',counts,1)
(out/'T1.tex').write_text(text)
ranks = data('friedman_rankings').set_index(['family','method']).mean_rank
tests = data('significance_pairwise')
wins = tests[tests.significant_05]
assert set(wins.family)=={'RF'}
target = data('targets').query("dataset=='APS' and family=='RF' and module=='main' and attained").groupby('method').annotations
assert target.count()['coreset']==target.count()['gain_coreset'] and target.median()['coreset']==target.median()['gain_coreset']
summary = data('summary').query("module=='main' and family=='RF' and dataset=='APS'").set_index('method')
tr = data('trajectories')
shift = tr.query("module=='shift' and family=='RF'").groupby('method').aulc.mean()
mask = data('robustness_paired').query("dataset=='PMSM' and scenario=='sensor_dropout' and method=='coreset'").delta_aulc.mean()
time = tr.query("module=='runtime' and dataset=='PMSM' and family=='LR'").groupby('method').acquisition_seconds.median()
orig = data('rare_fault_discovery').query("dataset=='APS' and prevalence==0.005 and initial_labels==5").set_index('method')
rep = data('replication_paired').query("dataset=='APS' and prevalence==0.005 and initial==5 and method=='coreset' and endpoint==45").iloc[0]
comps=pd.read_csv(out/'rq5.csv').query("rq5_holm < .05")
assert set(comps.classifier)=={'RF'} and (comps.global_holm>.05).all()
ordered=list(ranks['RF'].sort_values().index)
ordinal={3:'third',4:'fourth'}
values=dict(rank_rf=f"{ranks['RF','falcun']:.2f}",rank_lr=f"{ranks['LR','falcun']:.2f}",
    significant={7:'Seven'}[len(wins)],total=len(tests),target=target.count()['coreset'],labels=int(target.median()['coreset']),
    random_target=target.count()['random'],random_labels=int(target.median()['random']),
    old_discovery=f"{orig.loc['coreset','found_by_first_batch']}:{orig.loc['random','found_by_first_batch']}",
    new_discovery=f"{rep.method_discoveries}:{rep.random_discoveries}",shift_f=f"{shift['falcun']:.3f}",
    shift_r=f"{shift['random']:.3f}",mask=f"{-mask:.3f}",components={2:'Two'}[len(comps)],
    rank_mc=ordinal[1+ordered.index('margin_coreset')],rank_gh=ordinal[1+ordered.index('gain_herding')])
for key,method in [('r','random'),('m','margin_coreset')]:
    values['recall_'+key]=f'{summary.loc[method,"final_fault_recall_mean"]:.3f}'
    values['cost_'+key]=f'{summary.loc[method,"final_cost_per1000_mean"]:,.0f}'
for m in ('margin','falcun','uherding','batchbald'):
    values['time_'+m]=f'{time[m]:.3f}'
text=(folder/'T3.tex').read_text()
for key,value in values.items():
    text=text.replace('{'+key+'}',str(value))
(out/'T3.tex').write_text(text)
