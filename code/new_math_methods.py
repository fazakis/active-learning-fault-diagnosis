"""Transparent tabular adaptations of BADGE, BatchBALD, and author UHerding.
UHerding rule follows BorealisAI/uherding deep-al/pycls/al/uherding.py:
unit-normalized representations, minimum nonzero labeled distance RBF radius,
margin-weighted max-coverage greedy increments. Temperature fixed to1.
"""
import numpy as np
from sklearn.metrics import pairwise_distances
from acquisition_math import entropy,top

def acquire(method,p,b,rng,Xc,Xl,**kw):
 n=len(Xc);diag={'fallback_queries':0}
 if method=='badge':
  if kw['family']!='LR':raise ValueError('BADGE requires LR genuine gradients; RF unsupported')
  # First fitted bootstrap LR member, not raw RF probabilities or guessed gradients.
  q=p[0].copy();q[np.arange(n),q.argmax(1)]-=1
  z=np.c_[Xc,np.ones(n)];g=(q[:,:,None]*z[:,None,:]).reshape(n,-1);norm=(g*g).sum(1);selected=[int(top(norm,1,rng)[0])];d=((g-g[selected[0]])**2).sum(1)
  for _ in range(1,b):
   d[selected]=0
   if d.sum()<=1e-20:j=int(rng.choice(np.setdiff1d(np.arange(n),selected)));diag['fallback_queries']+=1
   else:j=int(rng.choice(n,p=d/d.sum()))
   selected.append(j);d=np.minimum(d,((g-g[j])**2).sum(1))
  diag.update(adapter='BADGE actual first-bootstrap LR gradients; committee target unchanged',gradient_dim=g.shape[1],zero_gradient_fraction=float(np.mean(norm<=1e-20)))
  return np.array(selected),diag
 if method=='batchbald':
  # Joint-label scenarios from a mixture: a single generating member for each scenario.
  # posterior member weights are updated after each selected variable/label.
  M,N,K=p.shape;S=128;gen=rng.integers(M,size=S);w=np.full((S,M),1/M);h=entropy(p);selected=[];gains=[];zeros=[];cum=np.cumsum(p,axis=2)
  for _ in range(b):
   pred=np.einsum('sm,mnk->snk',w,p,optimize=True);e_h=w@h;score=np.maximum((entropy(pred)-e_h).mean(0),0);score[selected]=-np.inf
   zeros.append(float(np.mean(score[np.isfinite(score)]<1e-12)));j=int(top(score,1,rng)[0]);gains.append(float(score[j]));selected.append(j)
   if score[j]<1e-12:diag['fallback_queries']+=1
   yy=(rng.random(S)[:,None]>cum[gen,j,:]).sum(1);yy=np.minimum(yy,K-1);lik=p[:,j,yy].T;w*=lik;den=w.sum(1,keepdims=True)
   if np.any(den<=0):raise FloatingPointError('zero probability sampled joint event')
   w/=den
  diag.update(adapter='BatchBALD bootstrap mixture;128 MonteCarlo joint scenarios',posterior_draws=M,joint_samples=S,marginal_information_nats=gains,zero_score_fraction=float(np.mean(zeros)),information_ceiling_nats=float(np.log(M)))
  return np.array(selected),diag
 if method=='uherding':
  X=np.vstack([Xl,Xc]);norm=np.linalg.norm(X,axis=1,keepdims=True);X=X/np.where(norm>0,norm,1);nl=len(Xl);d2=pairwise_distances(X,metric='sqeuclidean');ll=d2[:nl,:nl];positive=ll[np.triu_indices(nl,1)];positive=positive[positive>1e-24];radius2=float(positive.min()) if len(positive) else 1.;kernel=np.exp(-d2/radius2)
  q=np.sort(p.mean(0),axis=1);unc=np.r_[np.zeros(nl),1-(q[:,-1]-q[:,-2])];covered=kernel[:nl].max(0) if nl else np.zeros(len(X));selected=[];gains=[]
  for _ in range(b):
   score=(np.maximum(kernel[nl:]-covered,0)*unc).mean(1);score[selected]=-np.inf;j=int(top(score,1,rng)[0]);gains.append(float(score[j]));selected.append(j);covered=np.maximum(covered,kernel[nl+j])
   if score[j]<1e-14:diag['fallback_queries']+=1
  diag.update(adapter='UHerding author coverage rule;tabular standardized thenunitnorm;T=1',temperature=1.,adaptive_radius=float(np.sqrt(radius2)),marginal_coverage=gains,zero_score_fraction=float(np.mean(np.asarray(gains)<1e-14)),fallback_reason='random tie-breaking only if zero marginal coverage')
  return np.array(selected),diag
 raise ValueError(method)
