import argparse,hashlib,json,platform,time as clock
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .simulator import simulate,mixed,features,SCENARIOS,LOW,HIGH,PARAMETERS
from .evaluation import conformal_radius,bounded_intervals,measures
from .posterior import abc_posterior,grid_posterior,summary

def read_config(path):
    c=json.loads(Path(path).read_text());required={"seeds","n_train","n_calibration","n_test","n_library","n_posterior_cases","abc_k","n_time","forest_trees","mlp_max_iter"}
    if required!=set(c):raise ValueError(f"Config keys must match {required}")
    if not c["seeds"] or len(set(c["seeds"]))!=len(c["seeds"]) or any(not isinstance(s,int) or s<0 for s in c["seeds"]):raise ValueError("invalid seeds")
    if any(type(c[k])!=int or c[k]<1 for k in required-{"seeds"}):raise ValueError("expected positive integer counts")
    if c["n_posterior_cases"]>c["n_test"] or c["abc_k"]>c["n_library"] or c["n_time"]<3:raise ValueError("inconsistent config")
    return c

def models(seed,c):
    def mlp():return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),max_iter=c["mlp_max_iter"],early_stopping=True,random_state=seed)),transformer=StandardScaler())
    return {"ridge_nominal":make_pipeline(StandardScaler(),Ridge(alpha=1.0)),
        "forest_nominal":RandomForestRegressor(n_estimators=c["forest_trees"],min_samples_leaf=4,n_jobs=2,random_state=seed),
        "mlp_nominal":mlp(),"mlp_domain_randomized":mlp()}

def run(c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t=np.linspace(0,5,c["n_time"])
    cfg=json.dumps(c,sort_keys=True);(out/"config.json").write_text(json.dumps(c,indent=2));start=clock.perf_counter()
    rows=[];posterior_rows=[];ranks=[]
    for seed in c["seeds"]:
        streams=np.random.SeedSequence(seed).spawn(5+len(SCENARIOS))
        x,y=simulate(c["n_train"],np.random.default_rng(streams[0]),t)
        xm,ym=mixed(c["n_train"],np.random.default_rng(streams[1]),t)
        xc,yc=simulate(c["n_calibration"],np.random.default_rng(streams[2]),t)
        xcm,ycm=mixed(c["n_calibration"],np.random.default_rng(streams[3]),t)
        libx,liby=simulate(c["n_library"],np.random.default_rng(streams[4]),t)
        fitted=models(seed,c)
        for name,model in fitted.items():
            is_robust=name.endswith("randomized")
            xx,yy=(xm,ym) if is_robust else (x,y)
            model.fit(features(xx),yy)
        calibration_data={"nominal":(xc,yc),"mixture":(xcm,ycm)}
        rad={(name,cal):conformal_radius(yy,np.clip(model.predict(features(xx)),LOW,HIGH)) for name,model in fitted.items() for cal,(xx,yy) in calibration_data.items()}
        for i,scenario in enumerate(SCENARIOS):
            # Each test condition has an independent deterministic stream.
            case_stream,post_stream=streams[5+i].spawn(2)
            xt,yt=simulate(c["n_test"],np.random.default_rng(case_stream),t,scenario)
            for name,model in fitted.items():
                pred=np.clip(model.predict(features(xt)),LOW,HIGH)
                for cal in calibration_data:
                    lo,hi=bounded_intervals(pred,rad[name,cal])
                    rows.extend(dict(seed=seed,scenario=scenario,method=name,calibration=cal,**row) for row in measures(yt,pred,lo,hi))
            # SBC and predictive check on nominal only; ABC stress-test on all scenarios.
            rng=np.random.default_rng(post_stream)
            n=c["n_posterior_cases"]; sub=xt[:n];ys=yt[:n]
            for name in ("ABC_nominal_library","grid_nominal_likelihood"):
                pr=[];lo=[];hi=[]
                for j,obs in enumerate(sub):
                    if name.startswith("ABC"): samples,weights=abc_posterior(obs,libx,liby,c["abc_k"])
                    else: samples,weights=grid_posterior(obs,t)
                    mean,l,h,rank,pvalue=summary(samples,weights,ys[j],rng,t,obs)
                    pr.append(mean);lo.append(l);hi.append(h)
                    for pi,p in enumerate(PARAMETERS):
                        ranks.append(dict(seed=seed,scenario=scenario,method=name,case=j,parameter=p,posterior_cdf_rank=rank[pi],ppc_mean_tail_probability=pvalue))
                posterior_rows.extend(dict(seed=seed,scenario=scenario,method=name,**row) for row in measures(ys,np.asarray(pr),np.asarray(lo),np.asarray(hi)))
    result=pd.DataFrame(rows);post=pd.DataFrame(posterior_rows);rank=pd.DataFrame(ranks)
    result.to_csv(out/"prediction_metrics.csv",index=False);post.to_csv(out/"posterior_metrics.csv",index=False);rank.to_csv(out/"posterior_diagnostics.csv",index=False)
    cols=["mae","rmse","coverage","mean_width"]
    pred_summary=result.groupby(["scenario","method","calibration","parameter"])[cols].agg(["mean","std"]);pred_summary.columns=["_".join(x) for x in pred_summary.columns];pred_summary.reset_index().to_csv(out/"prediction_summary.csv",index=False)
    post_summary=post.groupby(["scenario","method","parameter"])[cols].agg(["mean","std"]);post_summary.columns=["_".join(x) for x in post_summary.columns];post_summary.reset_index().to_csv(out/"posterior_summary.csv",index=False)
    assert np.isfinite(result[cols].to_numpy()).all() and result.coverage.between(0,1).all() and post.coverage.between(0,1).all()
    # Nominal calibration used for the comparison, with distribution-shift scenarios labeled.
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,metric,title in zip(axes,["mae","coverage"],["Decay time: prediction error","Decay time: nominal-calibrated coverage"]):
        g=result.query("parameter=='decay_time' and calibration=='nominal'").groupby(["scenario","method"])[metric].mean().unstack().reindex(list(SCENARIOS))
        g.plot.bar(ax=ax,rot=20);ax.set_title(title);ax.set_xlabel("");ax.get_legend().remove()
        if metric=="coverage":ax.axhline(.9,color="black",linestyle="--",lw=1,label="90% target");ax.set_ylim(0,1.04)
        else:ax.set_ylabel("MAE (time units)")
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=4,fontsize=8);fig.tight_layout(rect=[0,.10,1,1]);fig.savefig(out/"stress_test.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for ax,(name,param) in zip(axes.ravel(),[(m,p) for m in post.method.unique() for p in PARAMETERS]):
        vals=rank.query("scenario=='nominal' and method==@name and parameter==@param").posterior_cdf_rank
        ax.hist(vals,bins=np.linspace(0,1,11),color="#3c88a7",edgecolor="white");ax.axhline(len(vals)/10,color="black",linestyle="--",lw=1);ax.set(title=name.replace("_"," ")+" / "+param,xlabel="Posterior CDF rank",ylabel="count")
    fig.tight_layout();fig.savefig(out/"nominal_sbc.png",dpi=150);plt.close(fig)
    manifest={"config_sha256":hashlib.sha256(cfg.encode()).hexdigest(),"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,"elapsed_seconds":round(clock.perf_counter()-start,3),"prediction_rows":len(result),"posterior_rows":len(post),"device":"CPU","checks":"finite metrics, valid coverage, independent random streams and config validation"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    return manifest

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--config",required=True);ap.add_argument("--out",required=True);args=ap.parse_args(argv);run(read_config(args.config),args.out)
if __name__=="__main__":main()
