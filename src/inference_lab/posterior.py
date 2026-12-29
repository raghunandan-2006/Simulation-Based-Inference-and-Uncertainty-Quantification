"""Likelihood-free nearest-simulation ABC and known-likelihood grid reference."""
import numpy as np
from .simulator import LOW,HIGH,forward

def grid_posterior(y,time,sigma=.08,grid_size=61):
    grid=np.array(np.meshgrid(np.linspace(LOW[0],HIGH[0],grid_size),np.linspace(LOW[1],HIGH[1],grid_size))).reshape(2,-1).T
    obs=np.isfinite(y)
    if not obs.any():raise ValueError("no observations")
    pred=forward(grid,time)[:,obs]
    ll=-.5*np.sum(((pred-y[obs])/sigma)**2,axis=1)
    weights=np.exp(ll-ll.max());weights/=weights.sum()
    return grid,weights

def abc_posterior(y,library_x,library_theta,k):
    obs=np.isfinite(y)
    if not obs.any() or not 1<=k<=len(library_x):raise ValueError("invalid ABC inputs")
    distances=np.mean((library_x[:,obs]-y[obs])**2,axis=1)
    idx=np.argpartition(distances,k-1)[:k]
    return library_theta[idx],np.full(k,1./k)

def summary(samples,weights,truth,rng,time,obs,sigma=.08,n_predictive=100):
    order=[]
    for i in range(2):
        ix=np.argsort(samples[:,i]);v=samples[ix,i];w=weights[ix];cdf=np.cumsum(w)
        lo,hi=np.interp([.05,.95],cdf,v)
        # Randomized posterior CDF rank handles ties from discrete grid.
        r=weights[samples[:,i]<truth[i]].sum()+rng.random()*weights[samples[:,i]==truth[i]].sum()
        order.append((lo,hi,r))
    selected=rng.choice(len(samples),size=n_predictive,p=weights)
    replicas=forward(samples[selected],time)+rng.normal(0,sigma,(n_predictive,len(time)))
    valid=np.isfinite(obs)
    observed_mean=obs[valid].mean();rep_mean=replicas[:,valid].mean(1)
    return weights@samples,np.asarray(order)[:,0],np.asarray(order)[:,1],np.asarray(order)[:,2],float(np.mean(rep_mean>=observed_mean))
