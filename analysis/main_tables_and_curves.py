from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=(Path(__file__).resolve().parents[1]/'results'); O=Path(__file__).resolve().parents[1]/'generated'
protocol=json.loads((P/'protocol.json').read_text()); data=json.loads((P/'datasets.json').read_text())
methods=protocol['methods']; datasets=list(data)
names=dict(zip(methods,['Random','Entropy','Margin','QBC/JS','Cost-D','CoreSet','CoreMSE$^{a}$','CoreLog$^{a}$','TypiClust','ProbCover','MaxHerding','DAL','Density-weighted','CAL','FALCUN','McPAL','BADGE','BatchBALD$^{b}$','ALCE','UHerding$^{c}$','Margin--CoreSet','Gain--Herding','Gain--CoreSet']))
names['gain_component']='Gain-only'
dnames={'HYDRAULIC':'Hydraulic','PADERBORN':'Paderborn','PMSM_STATOR':'Stator','DIESEL60dB':'Diesel','BRITO':'Brito'}
def dn(x):return dnames.get(x,x)
def tab(name,caption,label,cols,header,rows,note='',star=True,size='small'):
 env='table*' if star else 'table'
 s='\\begin{'+env+'}[t]\n\\caption{'+caption+'}\\label{'+label+'}\n\\centering\\'+size+'\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{'+cols+'}\n\\toprule\n'+' & '.join(header)+r' \\'+'\n\\midrule\n'
 s+='\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n'
 if note:s+='\\par\\vspace{3pt}\\begin{minipage}{\\linewidth}\\footnotesize '+note+'\\end{minipage}\n'
 s+='\\end{'+env+'}\n'
 if name.startswith('aulc_'): s=s.replace('[t]', '[!htbp]', 1)
 (O/(name+'.tex')).write_text(s)
S=pd.read_csv(P/'summary.csv'); M=S[(S.module=='main')&(S.scenario=='clean')].set_index(['dataset','family','method'])
for f in ['RF','LR']:
 for i,ds in enumerate([datasets[:8],datasets[8:]]):
  rows=[]
  for m in methods:
   row=[names[m]]
   for d in ds:
    if (d,f,m) not in M.index:row.append('--');continue
    r=M.loc[(d,f,m)];row.append(f"{r.aulc_mean:.3f} ({r.aulc_std:.3f})")
   rows.append(row)
  tab(f'aulc_{f}_{i}',f'{f}: normalized Macro-F1 learning-curve area. Higher is better.',f'tab:all{f}{i}','l'+'r'*len(ds),['Method']+[dn(d) for d in ds],rows,'Mean (sample SD) over paired split--seed runs. SD describes within-corpus variability, not uncertainty across independent corpora. A dash denotes an unsupported cell. Superscripts identify the adapters in Table~\\ref{tab:methods}.',size='scriptsize')
R=pd.read_csv(P/'friedman_rankings.csv').set_index(['family','method']); real=pd.read_csv(P/'real_only_rankings.csv').set_index(['family','method'])
rows=[]
for m in sorted([m for m in methods if m not in ['alce','badge']],key=lambda m:R.loc[('RF',m)].mean_rank)+['badge','alce']:
 vals=[]
 for f in ['RF','LR']:
  vals.extend([f'{R.loc[(f,m)].mean_rank:.2f}',f'{real.loc[(f,m)].mean_rank:.2f}'] if (f,m) in R.index else ['--','--'])
 rows.append([names[m]]+vals)
tab('ranks','Average ranks from corpus-mean AULC. Lower is better.','tab:ranks','lrrrr',['Method','RF: 15','RF: 13','LR: 15','LR: 13'],rows,'The 15-corpus analysis is primary. The 13-corpus descriptive sensitivity excludes AI4I and Diesel. There are 21 complete-corpus RF methods and 22 LR methods. ALCE is APS-only; BADGE is LR-only. Ranks from different classifier columns have different method counts.',star=False,size='scriptsize')
T=pd.read_csv(P/'significance_pairwise.csv'); rows=[]
om=pd.read_csv(P/'friedman_omnibus.csv')
tab('omnibus','Friedman tests of the corpus-level rankings.','tab:omnibus','lrrrrr',['Classifier','Corpora','Methods',r'$\chi_F^2$',r'$p_{\rm perm}$',r'$p_H$'],[[r.family,int(r.datasets),int(r.methods),f'{r.friedman_chi_square:.2f}',f'{r.permutation_p:.5f}',f'{r.p_holm:.5f}'] for r in om.itertuples()],'Each permutation test uses 20,000 within-corpus shuffles and the plus-one correction. Holm adjustment covers the two omnibus tests. These tests establish differences somewhere in the ranking, not superiority of every higher-ranked method.',size='small')
sigrows=[]
for r in T[T.significant_05].itertuples():
 a,b,delta=r.method_a,r.method_b,r.median_delta_aulc
 if delta<0:a,b,delta=b,a,-delta
 sigrows.append([r.family,names[a],names[b],f'{delta:+.3f}',f'{r.p_raw:.5f}',f'{r.p_holm:.5f}'])
tab('significant','All pairwise differences passing the global corrected 0.05 threshold.','tab:significant','lllrrr',['Classifier','Higher AULC','Comparator',r'Median $\Delta$',r'$p_{\rm raw}$',r'$p_H$'],sigrows,'These seven rows are the complete significant subset of 484 exact two-sided paired tests, including gain-only controls. Every displayed higher-AULC method wins on all fifteen corpora. No LR pair passes correction; undisplayed pairs are not established as equivalent.',size='small')
parents={'margin_coreset':['random','margin','coreset'],'gain_herding':['random','bemps_mse','uherding','gain_component'],'gain_coreset':['random','bemps_mse','coreset','gain_component']}
rq5=pd.read_csv(O/'rq5.csv').set_index(['classifier','combination','comparator'])
for m,ps in parents.items():
 for pa in ps:
  rr=[names[m],names[pa]]
  for f in ['RF','LR']:
   t=T[(T.family==f)&(((T.method_a==m)&(T.method_b==pa))|((T.method_b==m)&(T.method_a==pa)))].iloc[0]
   sign=1 if t.method_a==m else -1
   win,loss=(t.wins,t.losses) if sign==1 else (t.losses,t.wins)
   rr += [f'{sign*t.median_delta_aulc:+.3f}',f'{int(win)}/{int(t.ties)}/{int(loss)}',f"{t.p_holm:.3f} / {rq5.loc[(f,m,pa),'rq5_holm']:.4f}"]
  rows.append(rr)
tab('parents','Combination-minus-comparator AULC effects across the fifteen corpora.','tab:parents','llrr r rr r',['Combination','Comparator',r'RF $\Delta$', 'RF W/T/L','RF global / RQ5',r'LR $\Delta$','LR W/T/L','LR global / RQ5'],rows,r'$\Delta$ is the median of the fifteen paired corpus-mean differences. W/T/L counts positive/zero/negative differences. $p_H$ uses the global Holm family of 484 tests across both classifiers, not a correction limited to these rows. No displayed comparison passes 0.05.',size='small')
# APS table covers all named methods and both predictors without hiding limitations.
rows=[]
for m in methods:
 rr=[names[m]]
 for f in ['RF','LR']:
  if ('APS',f,m) not in M.index:rr+=['--']*3;continue
  r=M.loc[('APS',f,m)];rr += [f'{r.final_macro_f1_mean:.3f}',f'{r.final_fault_recall_mean:.3f}',f'{r.final_cost_per1000_mean:.1f}']
 rows.append(rr)
tab('aps','APS on its 16,000-row official test set at the final annotation budget.','tab:aps','lrrrrrr',['Method','RF F1','RF recall','RF cost','LR F1','LR recall','LR cost'],rows,'Values are means over 25 paired runs. Recall concerns APS failures. Cost per 1,000 test rows is 1,000 times $(10\\,\\mathrm{FP}+500\\,\\mathrm{FN})/16{,}000$. The prediction rule remains argmax; these costs do not tune its threshold.',size='scriptsize')
tr=pd.read_csv(P/'trajectories.csv'); selected=['random','margin','coreset','bemps_mse','uherding','falcun','margin_coreset','gain_herding','gain_coreset','gain_component']
rows=[]
for m in selected:
 r=[names[m]]
 for f in ['RF','LR']:
  s=tr[(tr.module=='shift')&(tr.method==m)&(tr.family==f)]
  if len(s):r += [f'{s.aulc.mean():.3f}',f'{s.final_macro_f1.mean():.3f}']
  else:r+=['--','--']
 rows.append(r)
tab('shift','CWRU: held-out-load evaluation over four loads and five seeds.','tab:shift','lrrrr',['Method','RF AULC','RF F1','LR AULC','LR F1'],rows,'Selected methods and all combination components are shown; complete supported results are available with the study data. These means describe different held-out loads, not a causal estimate of the effect of load.',star=False,size='scriptsize')
rb=pd.read_csv(P/'robustness_paired.csv');rows=[]
for m in selected:
 rows.append([names[m]]+[f'{rb[(rb.method==m)&(rb.dataset==d)&(rb.scenario==s)].delta_aulc.mean():+.3f}' for d in ['PMSM','APS'] for s in ['label_error','sensor_dropout']])
tab('robust','RF AULC change from each matched clean run.','tab:robust','lrrrr',['Method','PMSM label','PMSM sensor','APS label','APS sensor'],rows,'Label: 10\\% incorrect training annotations. Sensor: 20\\% missing feature cells. These are separate perturbations; the test labels stay clean. Each cell averages 25 paired differences. Selected methods and all combination components are shown; complete supported results are available with the study data.',size='small')
rare=pd.read_csv(P/'rare_discovery.csv');rows=[]
for m in selected:
 r=[names[m]]
 for d in ['APS','AI4I']:
  for prev in [.005,.02]:
   x=rare[(rare.method==m)&(rare.dataset==d)&(rare.prevalence==prev)&(rare.initial_size==5)]
   r.append(f'{100*x.discovery_censored.mean():.0f}\\%')
 rows.append(r)
tab('rare','RF: runs with no discovered fault after 400 labels, starting with five labels.','tab:rare','lrrrr',['Method','APS: 0.5\\%','APS: 2\\%','AI4I: 0.5\\%','AI4I: 2\\%'],rows,'Each cell contains 25 paired runs. No faults are forced into initialization. Undiscovered runs are right-censored; a smaller percentage is better. The data release also reports initialization with 20 labels and the observed acquisition-batch endpoint. Selected methods and all combination components are shown; complete supported results are available with the study data.',size='small')
rows=[]
for m in methods:
 r=[names[m]]
 for d in ['PMSM','APS']:
  for f in ['RF','LR']:
   x=tr[(tr.module=='runtime')&(tr.method==m)&(tr.dataset==d)&(tr.family==f)]
   r.append(f'{x.acquisition_seconds.median():.2f}' if len(x) else '--')
 rows.append(r)
tab('timing','Median total selection time per trajectory on one shared node (seconds).','tab:timing','lrrrr',['Method','PMSM RF','PMSM LR','APS RF','APS LR'],rows,'Two seeds per supported cell. Runs execute one process at a time on the same node, with one numerical thread. These times exclude fitting and prediction by the target committee; strategy-specific computations remain included. Values of 0.00 reflect rounding, not zero work. These are measured costs for these tasks, not universal speed rankings.',size='scriptsize')
# Learning curves; constant cap corpora ensure x checkpoints coincide.
cp=pd.read_csv(P/'checkpoints.csv.gz');show=['random','falcun','margin_coreset','gain_herding','gain_coreset']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,3,figsize=(7.1,4.3),sharex=True)
colors=['#444444','#147870','#2068b0','#c66e11','#8b3b92'];ls=['--','-', '-.', ':', (0,(5,1))]
for i,f in enumerate(['RF','LR']):
 for j,d in enumerate(['PMSM','APS','PADERBORN']):
  ax=axs[i,j]
  for m,c,l in zip(show,colors,ls):
   x=cp[(cp.module=='main')&(cp.dataset==d)&(cp.family==f)&(cp.method==m)&(cp.scenario=='clean')].groupby('budget').macro_f1.agg(['mean','std'])
   ax.plot(x.index*100,x['mean'],label=names[m].replace('--','–'),color=c,ls=l,lw=1.25)
  ax.set_title(f'{dn(d)} · {f}',fontweight='bold');ax.set_ylim(0,1.03);ax.grid(axis='y',alpha=.2);ax.set_xticks([1,5,10,15,20])
  if j==0:ax.set_ylabel('Macro-F1')
  if i==1:ax.set_xlabel('Labelled pool (%)')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,-.005),frameon=False)
fig.tight_layout(rect=[0,.095,1,1]);fig.savefig(O/'learning_curves.pdf',bbox_inches='tight');plt.close(fig)
