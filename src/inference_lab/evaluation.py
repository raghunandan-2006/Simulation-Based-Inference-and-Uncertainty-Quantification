import numpy as np
from .simulator import LOW,HIGH,PARAMETERS

def conformal_radius(y,pred,alpha=.1):
    if not 0<alpha<1 or len(y)!=len(pred) or len(y)<1:raise ValueError("invalid calibration inputs")
    k=int(np.ceil((len(y)+1)*(1-alpha)))
    return np.sort(np.abs(y-pred),axis=0)[k-1] if k<=len(y) else np.full(y.shape[1],np.inf)

def bounded_intervals(pred,radius):
    pred=np.clip(pred,LOW,HIGH)
    return np.clip(pred-radius,LOW,HIGH),np.clip(pred+radius,LOW,HIGH)

def wilson(p,n,z=1.95996398454):
    den=1+z*z/n;center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,center-half),min(1.,center+half)

def measures(y,pred,lo,hi):
    if not (y.shape==pred.shape==lo.shape==hi.shape) or not np.all(lo<=hi):raise ValueError("array mismatch")
    rows=[]
    for i,p in enumerate(PARAMETERS):
        err=pred[:,i]-y[:,i];coverage=float(np.mean((y[:,i]>=lo[:,i])&(y[:,i]<=hi[:,i])))
        a,b=wilson(coverage,len(y))
        rows.append(dict(parameter=p,mae=float(np.abs(err).mean()),rmse=float(np.sqrt(np.mean(err**2))),coverage=coverage,coverage_ci_low=a,coverage_ci_high=b,mean_width=float(np.mean(hi[:,i]-lo[:,i])),n=len(y)))
    return rows
