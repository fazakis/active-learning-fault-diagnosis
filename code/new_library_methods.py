"""Pinned scikit-activeml 1.0.0 strategies and declared sensor-feature adaptations.
Only paid labels and unlabeled candidate/reference features enter acquisition.
"""
import warnings,time,json
from pathlib import Path
_CONFIG=json.loads((Path(__file__).resolve().parents[1]/"protocol.json").read_text())
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVR
from sklearn.metrics import pairwise_distances
from skactiveml.base import SkactivemlClassifier
from skactiveml.classifier import SklearnClassifier
from skactiveml.pool import TypiClust,ProbCover,MaxHerding,DiscriminativeAL,ContrastiveAL,Falcun,ProbabilisticAL,CostEmbeddingAL
from acquisition_math import entropy,top
from typi_clust_fixed import TypiClustNoReplacement

class CachedCommittee(SkactivemlClassifier):
 def __init__(self,classes,features,probs):
  super().__init__(classes=classes)
  self.features=features;self.probs=probs
  self._lookup={np.ascontiguousarray(x).tobytes():v for x,v in zip(features,probs)}
  self.classes_=np.asarray(classes)
 def fit(self,X,y,sample_weight=None):return self
 def predict_proba(self,X,**kwargs):
  return np.array([self._lookup[np.ascontiguousarray(x).tobytes()] for x in X]).copy()

def acquire(method,p,b,rng,Xc,Xl,**kw):
 seed=int(rng.integers(2**31-1));k=p.shape[-1];yl=np.asarray(kw['y_l']);n=len(Xl);X=np.concatenate([Xl,Xc]);y=np.r_[yl.astype(float),np.full(len(Xc),np.nan)];candidates=np.arange(n,len(X));diag={'adapter':'scikit-activeml-1.0.0','single_class_start':bool(len(np.unique(yl))<2),'fallback_queries':0}
 clf=None
 if method in ['contrastive_al','falcun','mcpal']:
  probs=np.concatenate([kw['p_l'].mean(0),p.mean(0)]);clf=CachedCommittee(np.arange(k),X,probs)
 query={};obj=None
 if method=='typiclust':obj=TypiClustNoReplacement(random_state=seed,k=5,cluster_algo_dict={'n_init':1,'max_iter':100})
 elif method=='probcover':
  dist=pairwise_distances(X);positive=dist[np.triu_indices(len(X),1)];positive=positive[positive>1e-12];deltas=np.unique(np.r_[0.,np.quantile(positive,np.linspace(.001,.5,20))]) if len(positive) else np.array([0.])
  obj=ProbCover(n_classes=k,deltas=deltas,alpha=.95,random_state=seed,cluster_algo_dict={'n_init':1,'max_iter':100});diag['radius_search']='zero + 20 distance quantiles .001-.5'
 elif method=='maxherding':obj=MaxHerding(random_state=seed)
 elif method=='discriminative_al':
  obj=DiscriminativeAL(greedy_selection=True,random_state=seed);query['discriminator']=SklearnClassifier(LogisticRegression(C=1,max_iter=600,random_state=seed),classes=[0,1],random_state=seed);diag['discriminator']='LR; top-batch documented library greedy_selection=True'
 elif method=='contrastive_al':obj=ContrastiveAL(nearest_neighbors_dict={'n_neighbors':min(10,n)},random_state=seed);query.update(clf=clf,fit_clf=False)
 elif method=='falcun':obj=Falcun(gamma=10,random_state=seed);query.update(clf=clf,fit_clf=False)
 elif method=='mcpal':obj=ProbabilisticAL(prior=1,m_max=1,metric='rbf',metric_dict={'gamma':'mean'},random_state=seed);query.update(clf=clf,fit_clf=False)
 elif method=='alce':
  if kw['dataset']!='APS':raise ValueError('ALCE only prespecified for APS')
  obj=CostEmbeddingAL(classes=np.arange(k),base_regressor=SVR(),cost_matrix=kw['cost'],embed_dim=k,random_state=seed)
 elif method=='dwus':
  sim=np.exp(-pairwise_distances(Xc,X,metric='sqeuclidean')/max(1,X.shape[1]));density=sim.mean(1);score=entropy(p.mean(0))*density
  return top(score,b,rng),{**diag,'adapter':'explicit density-weighted entropy','kernel_gamma':1/max(1,X.shape[1]),'density_exponent':1,'zero_score_fraction':float(np.mean(score<1e-14))}
 elif method=='mc_eer':
  # One Monte Carlo hypothetical label per candidate, followed by actual refit.
  # Every sampled candidate remains eligible; reference size comes from the protocol.
  scores=[];t=time.perf_counter();Xe=kw['X_reference'];refits=0;single=0
  for j,x in enumerate(Xc):
   hyp=int(rng.choice(k,p=p[:,j,:].mean(0)));xx=np.vstack([Xl,x]);yy=np.r_[yl,hyp];classes=np.unique(yy)
   if len(classes)==1:q=np.zeros((len(Xe),k));q[:,classes[0]]=1;single+=1
   else:
    model=RandomForestClassifier(**_CONFIG.get("MC_EER_RF",_CONFIG["RF"]),random_state=seed) if kw['family']=='RF' else LogisticRegression(**_CONFIG['LR'],random_state=seed)
    with warnings.catch_warnings():warnings.simplefilter('ignore');model.fit(xx,yy)
    q=np.zeros((len(Xe),k));q[:,model.classes_.astype(int)]=model.predict_proba(Xe);refits+=1
   scores.append(float(np.max(q,axis=1).mean()))
  score=np.asarray(scores);diag.update(adapter='Monte-Carlo EER actual refit; single auxiliary classifier',hypothetical_label_draws_per_candidate=1,hypothetical_refits=refits,hypothetical_single_class_predictions=single,reference_n=len(Xe),hypothetical_seconds=time.perf_counter()-t,zero_score_fraction=float(np.mean(abs(score)<1e-14)))
  return top(score,b,rng),diag
 else:raise ValueError(method)
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always');chosen,utilities=obj.query(X,y,candidates=candidates,batch_size=b,return_utilities=True,**query)
 diag['acquisition_warning_counts']={c:sum(type(w.message).__name__==c for w in caught) for c in {type(w.message).__name__ for w in caught}}
 u=np.asarray(utilities)[:,n:];diag['zero_score_fraction']=float(np.mean(np.abs(u[0][np.isfinite(u[0])])<1e-14));diag['flat_score_steps']=int(sum(np.ptp(row[np.isfinite(row)])<1e-14 for row in u if np.any(np.isfinite(row))))
 if method=='typiclust':diag.update(typiclust_no_replacement_patch=True,cluster_exhaustion_steps=int(obj.exhaustion_steps_))
 if method=='probcover':diag['selected_radius']=float(obj.delta_max_)
 # Official zero-utility ties are part of the algorithm, not relabeled as a new method.
 if method=='falcun' and np.ptp(p.mean(0),axis=0).max()<1e-14:diag['fallback_queries']=b;diag['fallback_reason']='official FALCUN uniform relevance fallback for constant predictions'
 return np.asarray(chosen)-n,diag
