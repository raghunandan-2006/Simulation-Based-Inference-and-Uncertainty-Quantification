"""Optional GPU extension: amortized diagonal-Gaussian posterior approximation.
Not executed in the preparation environment, where PyTorch was unavailable.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

SEED=2027
T=np.linspace(0,5,25); SIGMA=.08
LOW=np.array([.7,.5]); HIGH=np.array([2.,3.])
def simulate(n,rng):
    theta=rng.uniform(LOW,HIGH,(n,2))
    clean=theta[:,0,None]*np.exp(-T/theta[:,1,None])
    return clean+rng.normal(0,SIGMA,clean.shape),theta
def main():
    torch.manual_seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    tree=np.random.SeedSequence(SEED).spawn(4)
    x,y=simulate(6000,np.random.default_rng(tree[0]))
    xc,yc=simulate(1000,np.random.default_rng(tree[1]))
    xt,yt=simulate(400,np.random.default_rng(tree[2]))
    xm,xs=x.mean(0),x.std(0);ym,ys=y.mean(0),y.std(0)
    norm=lambda z:torch.from_numpy(((z-xm)/xs).astype("float32"))
    target=lambda z:torch.from_numpy(((z-ym)/ys).astype("float32"))
    model=nn.Sequential(nn.Linear(25,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,4)).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    def nll(pred,targ):
        mu,log_sigma=pred[:,:2],pred[:,2:].clamp(-5,2)
        return (log_sigma+.5*((targ-mu)*torch.exp(-log_sigma))**2).mean()
    loader=DataLoader(TensorDataset(norm(x),target(y)),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    for epoch in range(70):
        model.train()
        for xb,yb in loader:
            opt.zero_grad()
            loss=nll(model(xb.to(device)),yb.to(device));loss.backward();opt.step()
        if (epoch+1)%10==0:
            model.eval()
            with torch.no_grad(): val=nll(model(norm(xc).to(device)),target(yc).to(device)).item()
            print(f"Epoch {epoch+1}: development NLL {val:.5f}")
    model.eval()
    with torch.no_grad():raw=model(norm(xt).to(device)).cpu().numpy()
    mu=raw[:,:2]*ys+ym
    sig=np.exp(np.clip(raw[:,2:],-5,2))*ys
    lo=np.maximum(LOW,mu-1.644853626951*sig)
    hi=np.minimum(HIGH,mu+1.644853626951*sig)
    rows=[]
    for i,param in enumerate(["amplitude","decay_time"]):
        rows.append(dict(parameter=param,mae=float(np.mean(np.abs(mu[:,i]-yt[:,i]))),nominal_90_coverage=float(np.mean((yt[:,i]>=lo[:,i])&(yt[:,i]<=hi[:,i]))),mean_interval_width=float(np.mean(hi[:,i]-lo[:,i]))))
    assert np.isfinite(mu).all() and np.all(sig>0)
    assert np.all(lo<=hi),"Posterior intervals outside prior support; inspect predictions"
    out=Path("results");out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"optional_torch_metrics.csv",index=False)
    (out/"optional_torch_summary.json").write_text(json.dumps({"device":str(device),"torch":torch.__version__,"seed":SEED,"epochs":70,"test_size":len(xt),"note":"Diagonal Gaussian amortized posterior approximation, uncalibrated intervals. No claim of exact Bayes posterior."},indent=2))
    print("Device:",device);print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__": main()
