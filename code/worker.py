import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,time,sys,traceback,hashlib,warnings,resource,signal
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,matthews_corrcoef,recall_score,confusion_matrix,average_precision_score,pairwise_distances
from acquisition_math import entropy,top,expected_score_vectors,bemps_batch,cost_matrix,sc
R=Path(__file__).resolve().parents[1];P=json.loads((R/'protocol.json').read_text())
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def fit_predict(X,y,L,targets,k,seed,family):
 imp=SimpleImputer(strategy='median',keep_empty_features=True);scale=StandardScaler();xl=scale.fit_transform(imp.fit_transform(X[L]));xt=[scale.transform(imp.transform(z)) if len(z) else np.empty((0,xl.shape[1])) for z in targets];out=[[] for z in xt];warn=[]
 for m in range(P['committee_members']):
  mseed=seed+m*103;idx=np.random.default_rng(mseed).integers(len(L),size=len(L));yy=y[L][idx];classes=np.unique(yy)
  if len(classes)>1:
   model=RandomForestClassifier(**P['RF'],random_state=mseed) if family=='RF' else LogisticRegression(**P['LR'],random_state=mseed)
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');model.fit(xl[idx],yy)
   warn.extend(type(w.message).__name__ for w in caught)
  for target,acc in zip(xt,out):
   q=np.zeros((len(target),k))
   if len(classes)==1:q[:,int(classes[0])]=1
   elif len(target):q[:,model.classes_.astype(int)]=model.predict_proba(target)
   acc.append(q)
 return [np.stack(z) for z in out],xl,xt,warn

def acquire(method,p,ref,b,c,rng,candidate_features,labelled_features,**kw):
 if method=='gain_component':
  score=expected_score_vectors(p,ref,'mse').mean(1)
  return top(score,b,rng),{'component_only':'Expected Brier gain, no clustering, no gating'}
 if method in ['margin_coreset','gain_herding','gain_coreset']:
  from combinations import acquire as combination_acquire
  return combination_acquire(method,p,ref,b,rng,candidate_features,labelled_features)
 if method in ['badge','batchbald','uherding']:
  from new_math_methods import acquire as new_acquire
  return new_acquire(method,p,b,rng,candidate_features,labelled_features,**kw)
 if method in ['typiclust','probcover','maxherding','discriminative_al','dwus','contrastive_al','falcun','mcpal','mc_eer','alce']:
  from new_library_methods import acquire as new_acquire
  return new_acquire(method,p,b,rng,candidate_features,labelled_features,**kw)
 if method=='random':return rng.choice(p.shape[1],b,replace=False),{}
 if method=='entropy':score=entropy(p.mean(0))
 elif method=='margin':q=np.sort(p.mean(0),axis=1);score=-(q[:,-1]-q[:,-2])
 elif method=='qbc_js':score=entropy(p.mean(0))-entropy(p).mean(0)
 elif method=='cost_disagreement':score=sc(p,c)
 elif method.startswith('bemps_'):
  v=expected_score_vectors(p,ref,'mse' if method=='bemps_mse' else 'log');return bemps_batch(v,b,rng)
 elif method=='coreset':
  dist=pairwise_distances(candidate_features,labelled_features,metric='sqeuclidean').min(1);selected=[];tie=rng.random(len(dist))
  for _ in range(b):
   j=np.lexsort((tie,-np.round(dist,12)))[0];selected.append(j);dist=np.minimum(dist,((candidate_features-candidate_features[j])**2).sum(1));dist[selected]=-np.inf
  return np.array(selected),{}
 else:raise ValueError(method)
 return top(score,b,rng),{'zero_score_fraction':float(np.mean(np.abs(score)<1e-14))}

def evaluate(p,y,dataset):
 k=p.shape[1];pred=p.argmax(1);cm=confusion_matrix(y,pred,labels=np.arange(k));rec=recall_score(y,pred,labels=np.arange(k),average=None,zero_division=0)
 d={'macro_f1':float(f1_score(y,pred,labels=np.arange(k),average='macro',zero_division=0)),'mcc':float(matthews_corrcoef(y,pred)),'fault_recall':float(rec[1:].mean()),'worst_class_recall':float(rec.min()),'class_recall':rec.tolist(),'confusion_matrix':cm.tolist(),'pr_auc':None,'cost_total':None,'cost_per1000':None,'FP':None,'FN':None}
 if k==2:
  tn,fp,fn,tp=cm.ravel();d.update(FP=int(fp),FN=int(fn),TP=int(tp),TN=int(tn),pr_auc=float(average_precision_score(y,p[:,1])))
  if dataset=='APS':d.update(cost_total=int(10*fp+500*fn),cost_per1000=float((10*fp+500*fn)*1000/len(y)))
 return d

def acquisition_counts(job,n):
 if job['module']=='rare':
  initial=job['initial_size']; end=min(P['rare'].get('final_annotations',400),n); batch=P['rare'].get('acquisition_batch',40)
 else:
  initial=max(P.get('initial_min',20),int(np.ceil(P.get('initial_fraction',.01)*n)))
  end=min(n,int(np.ceil(P.get('final_fraction',.2)*n)))
  batch=max(1,int(np.ceil(P.get('acquisition_batch_fraction',.02)*n)))
 assert initial<end<=n
 counts=list(range(initial,end,batch))+[end]
 assert max(np.diff(counts))<=P['candidate_cap']
 return counts

def run(job,out=None):
 start=time.perf_counter();dataset=job['dataset'];f=job['fold'];seed=job['seed'];method=job['method'];family=job['family'];data=np.load(R/'data'/(job['data_key']+'.npz'));X,y,V,v=[data[z].copy() for z in ['X','y','V','v']];k=int(max(np.max(y),np.max(v)))+1;base=100000*f+seed*1000;obs=y.copy();scenario=job.get('scenario','clean');perturb={}
 if scenario=='label_error':
  prng=np.random.default_rng(base+7721);flip=prng.choice(len(y),int(.1*len(y)),replace=False);obs[flip]=(y[flip]+prng.integers(1,k,len(flip)))%k;perturb={'changed':len(flip),'annotation_sha256':digest(obs)}
 if scenario=='sensor_dropout':
  prng=np.random.default_rng(base+8813)
  for a in [X,V]:
   positions=prng.choice(a.size,int(.2*a.size),replace=False);a.flat[positions]=np.nan
  perturb={'pool_features_sha256':digest(X),'validation_features_sha256':digest(V),'mask_fraction':.2}
 counts=acquisition_counts(job,len(y))
 L=np.random.default_rng(base).choice(len(y),counts[0],replace=False);initial=L.tolist();initial_classes=np.bincount(y[L],minlength=k).tolist();reference=np.random.default_rng(base+17).choice(np.setdiff1d(np.arange(len(y)),L),min(P['reference_cap'],len(y)-len(L)),replace=False)
 if method=='full_reference':
  L=np.arange(len(y));counts=[len(y)];initial=L.tolist();initial_classes=np.bincount(y,minlength=k).tolist();reference=np.array([],dtype=int)
 rows=[];acquisitions=[];predictions=[];acq_total=fit_total=0.;warning_counts={}
 for step,count in enumerate(counts):
  assert len(L)==count and len(np.unique(L))==len(L)
  remaining=np.setdiff1d(np.arange(len(y)),L);cand=np.random.default_rng(base+step*31+901).choice(remaining,min(P['candidate_cap'],len(remaining)),replace=False)
  t=time.perf_counter();(pv,pc,pr,pl),xl,xt,warn=fit_predict(X,obs,L,[V,X[cand],X[reference],X[L]],k,base+step*101,family);ft=time.perf_counter()-t;fit_total+=ft
  for w in warn:warning_counts[w]=warning_counts.get(w,0)+1
  mean=pv.mean(0);assert np.isfinite(mean).all() and np.allclose(mean.sum(1),1);predictions.append(mean.copy())
  d=evaluate(mean,v,dataset);d.update(budget=count/len(y),annotations=count,validation_n=len(v),pool_n=len(y),label_counts=np.bincount(obs[L],minlength=k).tolist(),true_label_counts=np.bincount(y[L],minlength=k).tolist(),fit_seconds=ft,elapsed_seconds=time.perf_counter()-start);rows.append(d)
  if step+1<len(counts):
   b=counts[step+1]-count
   assert b<=len(cand), 'Acquisition batch exceeds eligible candidate count'
   t=time.perf_counter();sel,diag=acquire(method,pc,pr,b,cost_matrix(k,dataset),np.random.default_rng(base+step*31+997),xt[1],xl,y_l=obs[L],p_l=pl,dataset=dataset,family=family,cost=cost_matrix(k,dataset),X_reference=xt[2]);acq_total+=time.perf_counter()-t
   assert len(sel)==b and len(set(sel.tolist()))==b
   selected=cand[sel];acquisitions.append({'from_annotations':count,'to_annotations':counts[step+1],'candidate_indices':cand.tolist(),'selected_pool_indices':selected.tolist(),**diag});L=np.concatenate([L,selected])
 hits=np.flatnonzero(y[L]>0);first=int(hits[0]+1) if len(hits) else None;batch_first=next((c for c in counts if first is not None and c>=first),None)
 aulc=None if method=='full_reference' else float(np.trapezoid([r['macro_f1'] for r in rows],[r['budget'] for r in rows])/(rows[-1]['budget']-rows[0]['budget']))
 cost_aulc=None if dataset!='APS' or method=='full_reference' else float(np.trapezoid([r['cost_per1000'] for r in rows],[r['budget'] for r in rows])/(rows[-1]['budget']-rows[0]['budget']))
 if out is not None:np.savez_compressed(out/(job['id']+'_predictions.npz'),probabilities=np.array(predictions),targets=v,annotations=np.array(counts))
 return {**job,'status':'completed','initial_indices':initial,'initial_class_counts':initial_classes,'reference_indices':reference.tolist(),'rows':rows,'acquisitions':acquisitions,'aulc':aulc,'cost_aulc':cost_aulc,'runtime_seconds':time.perf_counter()-start,'fit_seconds':fit_total,'acquisition_seconds':acq_total,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'selected_final_indices':L.tolist(),'first_fault_annotation':first,'first_fault_batch_end':batch_first,'discovery_censored':first is None,'censor_at':len(L),'perturbation':perturb,'warnings':warning_counts}

def timed_out(signum,frame): raise TimeoutError('Prespecified trajectory wall limit exceeded')
def main():
 signal.signal(signal.SIGALRM,timed_out)
 plan=json.loads(Path(sys.argv[1]).read_text());out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
 for job in plan:
  dest=out/(job['id']+'.json')
  if dest.exists():continue
  try:
   signal.alarm(P.get('trajectory_timeout_seconds',7200));result=run(job,out);signal.alarm(0);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(dest);print(job['id'],'OK',round(result['runtime_seconds'],2),flush=True)
  except Exception:
   signal.alarm(0)
   (out/(job['id']+'.error.txt')).write_text(traceback.format_exc());print(job['id'],'FAILED',flush=True)
if __name__=='__main__':main()
