"""Frozen five-bootstrap acquisition adaptations; no oracle labels in this module."""
import numpy as np
from sklearn.cluster import KMeans

def cost_matrix(k,dataset):
 c=np.ones((k,k))-np.eye(k)
 if dataset=='APS':c=np.array([[0.,10.],[500.,0.]])
 return c

def regret(p,c):
 risks=p@c; act=(p.mean(0)@c).argmin(-1)
 return np.maximum(0,np.take_along_axis(risks,act[None,:,None],axis=2)[...,0]-risks.min(-1)).T

def sc(p,c):return (p.mean(0)@c).min(-1)-(p@c).min(-1).mean(0)
def threshold_score(p,t):
 v=p[:,:,1];return np.maximum(0,np.minimum((1-t)*v.mean(0),t*(1-v.mean(0)))-np.minimum((1-t)*v,t*(1-v)).mean(0))
def entropy(p):return -(p*np.log(np.maximum(p,1e-300))).sum(-1)
def top(s,b,rng):
 # Random tie-break, deterministic conditional on paired RNG; do not perturb unequal scores.
 return np.lexsort((rng.random(len(s)),-np.round(s,14)))[:b]
def concave_batch(coords,b,rng):
 w=coords**2;total=np.zeros(w.shape[1]);sel=[];avail=np.ones(len(w),bool);tie=rng.random(len(w))
 for _ in range(b):
  gain=(np.sqrt(total+w)-np.sqrt(total)).mean(1);gain[~avail]=-np.inf
  j=np.lexsort((tie,-np.round(gain,14)))[0];sel.append(j);avail[j]=False;total+=w[j]
 return np.array(sel)

def expected_score_vectors(p,ref,kind,weights=None):
 """BEMPS paper Alg1: sum_y q(y)G(q_ref|x,y)-G(q_ref).
 Posterior member weight p_m(y|x)/sum_m p_m(y|x). Zero-prob labels contribute zero.
 weighted log G(p)=sum_k w_k p_k log(w_k p_k / sum_l w_l p_l).
 """
 m,n,k=p.shape;q=p.mean(0);base=ref.mean(0)
 def G(v):
  if kind=='mse':return (v*v).sum(-1)
  if weights is None:return -entropy(v)
  a=v*weights;return (a*np.log(np.maximum(a/np.maximum(a.sum(-1,keepdims=True),1e-300),1e-300))).sum(-1)
 out=np.zeros((n,ref.shape[1]))
 for start in range(0,n,64):
  z=p[:,start:start+64,:].transpose(1,2,0);s=z.sum(-1,keepdims=True)
  w=np.divide(z,s,out=np.full_like(z,1/m),where=s>0)
  post=np.einsum('nym,mrk->nyrk',w,ref,optimize=True)
  out[start:start+64]=np.einsum('ny,nyr->nr',q[start:start+64],G(post))-G(base)
 out=np.maximum(0,out)
 if weights is not None:out/=np.mean((base*weights).sum(-1))
 return out

def bemps_batch(v,b,rng):
 inds=top(v.mean(1),max(b,int(np.ceil(.5*len(v)))),rng)
 # Unique finite score representations only. Degenerate cluster count < budget: random tie-fill.
 data=v[inds];scale=max(np.max(np.abs(data)),1e-30);data=data/scale
 uniq=np.unique(np.round(data,12),axis=0);n_clusters=min(b,len(uniq))
 if n_clusters==1:
  chosen=[int(inds[np.argmin(np.sum((data-data.mean(0))**2,axis=1))])]
 else:
  km=KMeans(n_clusters=n_clusters,n_init=1,max_iter=30,random_state=int(rng.integers(2**31-1))).fit(data)
  chosen=[]
  for center in km.cluster_centers_:
   dist=((data-center)**2).sum(1)
   for j in np.lexsort((rng.random(len(dist)),np.round(dist,14))):
    if int(inds[j]) not in chosen:chosen.append(int(inds[j]));break
 if len(chosen)<b:
  rest=np.array([i for i in inds if i not in chosen]);chosen.extend(rng.choice(rest,b-len(chosen),replace=False).tolist())
 return np.array(chosen),{'distinct_bemps_vectors':len(uniq),'effective_clusters':n_clusters}

