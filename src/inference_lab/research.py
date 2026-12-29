"""V5 experiment: does adaptive conformal reduce intervals without worsening coverage?"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .simulator import mixed,simulate,SCENARIOS,LOW,HIGH,forward
from .probabilistic import ProbabilisticRegressor
from .evaluation import measures
from .tracking import register

def novel(n,rng,t):
    # Previously unseen contiguous missing block and time-dependent noise.
    y=rng.uniform(LOW,HIGH,(n,2)); x=forward(y,t)+rng.normal(size=(n,len(t)))*np.linspace(.06,.26,len(t))
    for i,start in enumerate(rng.integers(1,len(t)-6,size=n)):
        x[i,start:start+6]=np.nan
    return x,y

def run(out,device="cpu",smoke=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    c=dict(seeds=[421,537,659] if not smoke else [421],n_train=18000 if not smoke else 600,n_cal=4000 if not smoke else 150,n_test=2000 if not smoke else 60,n_time=24,epochs=34 if not smoke else 2,device=device)
    t=np.linspace(0,5,c["n_time"]); rows=[]; histories=[]; start=time.perf_counter()
    for seed in c["seeds"]:
        streams=np.random.SeedSequence(seed).spawn(2+len(SCENARIOS)+1)
        x,y=mixed(c["n_train"],np.random.default_rng(streams[0]),t)
        xc,yc=mixed(c["n_cal"],np.random.default_rng(streams[1]),t)
        model=ProbabilisticRegressor(len(t),seed,device)
        hist=model.fit(x,y,seed+1,epochs=c["epochs"])
        histories += [dict(seed=seed,epoch=i+1,loss=v) for i,v in enumerate(hist)]
        model.calibrate(xc,yc); 
        if seed==c["seeds"][0]: model.save(out/"inference_model.npz")
        for k,scenario in enumerate([*SCENARIOS,"unseen_block_shift"]):
            rng=np.random.default_rng(streams[k+2])
            xt,yt=novel(c["n_test"],rng,t) if scenario=="unseen_block_shift" else simulate(c["n_test"],rng,t,scenario)
            for method in ["global","adaptive","raw_gaussian"]:
                if method=="raw_gaussian":
                    p,s=model.predict(xt);lo=np.clip(p-1.64485*s,LOW,HIGH);hi=np.clip(p+1.64485*s,LOW,HIGH)
                else:p,lo,hi=model.intervals(xt,adaptive=(method=="adaptive"))
                rows += [dict(seed=seed,scenario=scenario,method=method,**m) for m in measures(yt,p,lo,hi)]
    df=pd.DataFrame(rows); assert np.isfinite(df[["mae","coverage","mean_width"]]).all().all()
    df.to_csv(out/"research_metrics.csv",index=False);pd.DataFrame(histories).to_csv(out/"learning_curves.csv",index=False)
    summary=df.groupby(["scenario","method","parameter"])[["mae","coverage","mean_width"]].mean().reset_index()
    summary.to_csv(out/"research_summary.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    d=summary.query("parameter=='decay_time'")
    for ax,col,title in zip(axes,["coverage","mean_width"],["Empirical coverage (target 90%)","Mean interval width"]):
        d.pivot(index="scenario",columns="method",values=col).plot.bar(ax=ax,rot=25);ax.set_title(title);ax.set_xlabel("");ax.legend(fontsize=8)
        if col=="coverage":ax.axhline(.9,ls="--",color="black");ax.set_ylim(0,1.05)
    fig.tight_layout();fig.savefig(out/"adaptive_calibration.png",dpi=150);plt.close(fig)
    info={"rows":len(df),"heldout_cases":len(c["seeds"])*c["n_test"]*(len(SCENARIOS)+1),"elapsed_sec":round(time.perf_counter()-start,3)}
    print(json.dumps(info));return register(out,"adaptive_conformal",c,info)
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--smoke",action="store_true");a=p.parse_args();run(a.out,a.device,a.smoke)
if __name__=="__main__":main()
