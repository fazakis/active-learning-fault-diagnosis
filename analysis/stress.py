from pathlib import Path
import json,hashlib,re
import pandas as pd
D=(Path(__file__).resolve().parents[1]/'results');O=Path(__file__).resolve().parents[1]/'generated'
methods=json.loads((D/'protocol.json').read_text())['methods']
names=dict(zip(methods,['Random','Entropy','Margin','QBC/JS','Cost-D','CoreSet','CoreMSE$^{a}$','CoreLog$^{a}$','TypiClust','ProbCover','MaxHerding','DAL','Density-weighted','CAL','FALCUN','McPAL','BADGE','BatchBALD$^{b}$','ALCE','UHerding$^{c}$','Margin--CoreSet','Gain--Herding','Gain--CoreSet']))
names['gain_component']='Gain-only'
tr=pd.read_csv(D/'trajectories.csv');rb=pd.read_csv(D/'robustness_paired.csv');ra=pd.read_csv(D/'rare_discovery.csv')
checks={}
def table(stem,caption,head,rows,note):
 text=r'\begin{table*}[t]'+'\n'+r'\caption{'+caption+'}\\label{tab:'+stem+'}\n'+r'\centering\small\setlength{\tabcolsep}{4pt}'+'\n'+r'\begin{tabular}{lrrrr}\toprule'+'\n'+' & '.join(head)+r' \\'+'\n'+r'\midrule'+'\n'
 text+='\n'.join(' & '.join(r)+r' \\' for r in rows)+'\n'+r'\bottomrule\end{tabular}'+'\n'+r'\par\smallskip\begin{minipage}{\textwidth}\footnotesize '+note+r'\end{minipage}'+'\n'+r'\end{table*}'+'\n'
 (O/(stem+'.tex')).write_text(text)
for stem,df in [('shift',tr[tr.module=='shift']),('rare',ra),('robust',rb)]:
 avail=set(df.method)-{'full_reference'}
 ordered=[m for m in methods+['gain_component'] if m in avail]
 assert set(ordered)==avail and len(ordered)==14
 checks[stem]={'methods':ordered,'named_methods':13,'gain_control':1}
 rows=[]
 for m in ordered:
  vals=[]
  if stem=='shift':
   for f in ['RF','LR']:
    x=df[(df.method==m)&(df.family==f)]
    assert len(x)==20 and not x.duplicated(['fold','seed']).any()
    vals.extend([f'{x.aulc.mean():.3f}',f'{x.final_macro_f1.mean():.3f}'])
  elif stem=='rare':
   assert set(df.family)=={'RF'}
   for d in ['APS','AI4I']:
    for prev in [.005,.02]:
     x=df[(df.method==m)&(df.dataset==d)&(df.prevalence==prev)&(df.initial_size==5)]
     assert len(x)==25 and not x.duplicated(['fold','seed']).any()
     vals.append(f'{100*x.discovery_censored.mean():.0f}\\%')
  else:
   assert set(df.family)=={'RF'}
   for d in ['PMSM','APS']:
    for sc in ['label_error','sensor_dropout']:
     x=df[(df.method==m)&(df.dataset==d)&(df.scenario==sc)]
     assert len(x)==25 and not x.duplicated(['fold','seed']).any()
     vals.append(f'{x.delta_aulc.mean():+.3f}')
  rows.append([names[m]]+vals)
 if stem=='shift':
  table(stem,'CWRU: held-out-load evaluation over four loads and five seeds.',['Method','RF AULC','RF F1','LR AULC','LR F1'],rows,'All 13 named methods measured in the transfer module and the gain-only control are shown. Each cell averages 20 paired runs. These means describe held-out loads, not an isolated causal effect of load or verified unseen-bearing performance.')
 elif stem=='rare':
  table(stem,'RF: runs with no discovered fault after 400 labels, starting with five labels.',['Method',r'APS: 0.5\%',r'APS: 2\%',r'AI4I: 0.5\%',r'AI4I: 2\%'],rows,'All 13 named methods measured in the rare-fault module and the gain-only control are shown. Each cell contains 25 paired runs. No faults are forced into initialization. Undiscovered runs are right-censored; a smaller percentage is better. The data release also reports initialization with 20 labels and the observed acquisition-batch endpoint.')
 else:
  table(stem,'RF AULC change from each matched clean run.',['Method','PMSM label','PMSM sensor','APS label','APS sensor'],rows,r'All 13 named methods measured in the robustness module and the gain-only control are shown. Label: 10\% incorrect training annotations. Sensor: 20\% missing feature cells. These are separate perturbations; test labels stay clean. Each cell averages 25 paired differences.')
checks['source_hashes']={f:hashlib.sha256((D/f).read_bytes()).hexdigest() for f in ['trajectories.csv','rare_discovery.csv','robustness_paired.csv','protocol.json']};checks['passed']=True
(O/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
