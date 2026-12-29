"""Controlled physical inverse problem with explicitly modelled measurement shifts."""
import numpy as np

LOW=np.array([.7,.5]); HIGH=np.array([2.,3.]); PARAMETERS=("amplitude","decay_time")
SCENARIOS={
    "nominal":dict(sigma=.08,missing=0.,heavy_tail=False),
    "high_noise":dict(sigma=.16,missing=0.,heavy_tail=False),
    "heavy_tail":dict(sigma=.08,missing=0.,heavy_tail=True),
    "missing":dict(sigma=.08,missing=.35,heavy_tail=False),
    "combined":dict(sigma=.16,missing=.35,heavy_tail=True),
}

def forward(theta,time):
    theta=np.asarray(theta)
    return theta[...,0,None]*np.exp(-time/theta[...,1,None])

def simulate(n,rng,time,scenario="nominal"):
    if n<1 or scenario not in SCENARIOS:raise ValueError("invalid simulation condition")
    theta=rng.uniform(LOW,HIGH,(n,2));mu=forward(theta,time);spec=SCENARIOS[scenario]
    noise=(rng.standard_t(3,mu.shape)/np.sqrt(3) if spec["heavy_tail"] else rng.normal(size=mu.shape))*spec["sigma"]
    mask=rng.random(mu.shape)>=spec["missing"]
    # Guarantee an identifiably nonempty measurement, not an accurate inference.
    mask[:,0]=True
    return np.where(mask,mu+noise,np.nan),theta

def mixed(n,rng,time):
    pieces=[simulate(n//len(SCENARIOS)+(i<n%len(SCENARIOS)),rng,time,s) for i,s in enumerate(SCENARIOS) if n//len(SCENARIOS)+(i<n%len(SCENARIOS))>0]
    x=np.vstack([p[0] for p in pieces]);y=np.vstack([p[1] for p in pieces])
    order=rng.permutation(len(y));return x[order],y[order]

def features(x):
    """Missing values do not turn into indistinguishable zero measurements."""
    return np.column_stack((np.nan_to_num(x,nan=0.),np.isfinite(x).astype(float)))
