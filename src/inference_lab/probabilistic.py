"""Heteroscedastic neural conditional Gaussian inference with conformal safeguards."""
import numpy as np
from .neural import DenseNet
from .simulator import features, LOW, HIGH, mixed, simulate, SCENARIOS
from .evaluation import conformal_radius

CENTER=(LOW+HIGH)/2
SCALE=(HIGH-LOW)/2

class ProbabilisticRegressor:
    def __init__(self,n_time,seed,device="cpu"):
        self.n_time=n_time
        self.net=DenseNet([2*n_time,64,32,4],seed,device)

    def fit(self,x,y,seed=10,epochs=35,batch=512,lr=.002):
        rng=np.random.default_rng(seed); xx=features(x); yy=(y-CENTER)/SCALE
        self.center=xx.mean(axis=0); self.scale=np.maximum(xx.std(axis=0),.05)
        xx=(xx-self.center)/self.scale; xp=self.net.xp; history=[]
        for _ in range(epochs):
            ids=rng.permutation(len(y)); losses=[]
            for idx in np.array_split(ids,int(np.ceil(len(ids)/batch))):
                a=self.net.forward(xx[idx]); z=a[-1]; target=xp.asarray(yy[idx])
                mu=z[:,:2]; raw=z[:,2:]; log_s=xp.clip(raw,-4,1)
                delta=mu-target; precision=xp.exp(-2*log_s)
                loss=.5*delta**2*precision+log_s
                grad=xp.concatenate([delta*precision,(1-delta**2*precision)*((raw>=-4)&(raw<=1))],axis=1)/target.size
                self.net.update(a,grad,lr); losses.append(float(loss.mean()))
            history.append(float(np.mean(losses)))
        return history

    def predict(self,x):
        z=self.net.predict((features(np.asarray(x))-self.center)/self.scale)
        return np.clip(z[:,:2]*SCALE+CENTER,LOW,HIGH), np.exp(np.clip(z[:,2:],-4,1))*SCALE

    def calibrate(self,x,y,alpha=.1):
        p,s=self.predict(x)
        self.global_radius=conformal_radius(y,p,alpha)
        self.adaptive_radius=conformal_radius((y-p)/s,np.zeros_like(y),alpha)

    def intervals(self,x,adaptive=True):
        p,s=self.predict(x); r=s*self.adaptive_radius if adaptive else self.global_radius
        return p,np.clip(p-r,LOW,HIGH),np.clip(p+r,LOW,HIGH)

    def save(self,path):
        np.savez_compressed(path,center=self.center,scale=self.scale,n_time=self.n_time,global_radius=self.global_radius,adaptive_radius=self.adaptive_radius,**self.net.state())

    @classmethod
    def load(cls,path,device="cpu"):
        with np.load(path,allow_pickle=False) as data:
            m=cls(int(data["n_time"]),1,device); m.net=DenseNet.restore(data,device)
            for name in ["center","scale","global_radius","adaptive_radius"]:
                a=data[name]; setattr(m,name,a)
                if not np.isfinite(a).all(): raise ValueError("invalid model")
        return m
