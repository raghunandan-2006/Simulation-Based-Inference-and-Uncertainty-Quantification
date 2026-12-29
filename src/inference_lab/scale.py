"""Batch inference throughput benchmark, including batching equality check."""
import argparse,time
from pathlib import Path
import numpy as np
import pandas as pd
from .probabilistic import ProbabilisticRegressor
from .simulator import simulate
from .tracking import register
def run(model_path,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);m=ProbabilisticRegressor.load(model_path);t=np.linspace(0,5,m.n_time)
    rng=np.random.default_rng(692);rows=[]
    x,_=simulate(128,rng,t,"combined")
    assert np.allclose(m.predict(x)[0],np.vstack([m.predict(x[:64])[0],m.predict(x[64:])[0]]),atol=1e-9)
    for n in [1000,10000,50000,100000]:
        rates=[]
        for rep in range(3):
            total=0.;count=0;checksum=0.
            while count<n:
                k=min(2048,n-count);x,_=simulate(k,rng,t,"combined")
                s=time.perf_counter();p,l,h=m.intervals(x);total+=time.perf_counter()-s
                assert np.isfinite(p).all() and (l<=h).all();count+=k;checksum+=float(p.sum())
            rates.append(n/total)
        rows.append(dict(n=n,batch_size=2048,repeats=3,median_predictions_sec=float(np.median(rates)),min_predictions_sec=float(np.min(rates))))
    pd.DataFrame(rows).to_csv(out/"throughput.csv",index=False)
    return register(out,"batch_throughput",{"counts":[1000,10000,50000,100000],"repeats":3}, {"max_rows":100000,"batch_consistency":True})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.model,a.out)
