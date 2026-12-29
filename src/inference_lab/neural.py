"""Small reproducible dense network with NumPy / optional CuPy computation."""
import numpy as np

def backend(device):
    if device=="cpu": return np
    if device=="cuda":
        import cupy
        if cupy.cuda.runtime.getDeviceCount()<1: raise RuntimeError("CUDA device unavailable")
        return cupy
    raise ValueError("device must be cpu or cuda")

def to_host(a):
    return a.get() if hasattr(a,"get") else np.asarray(a)

class DenseNet:
    def __init__(self, widths, seed=1, device="cpu"):
        self.xp=backend(device); self.device=device; self.widths=list(widths)
        rng=np.random.default_rng(seed)
        self.W=[self.xp.asarray(rng.normal(0,np.sqrt(2/(a+b)),(a,b))) for a,b in zip(widths,widths[1:])]
        self.b=[self.xp.zeros(b) for b in widths[1:]]
        self.step=0
        self.m=[self.xp.zeros_like(p) for p in self.W+self.b]
        self.v=[self.xp.zeros_like(p) for p in self.W+self.b]

    def forward(self,x):
        xp=self.xp; a=[xp.asarray(x)]
        for i,(w,b) in enumerate(zip(self.W,self.b)):
            z=a[-1]@w+b
            a.append(xp.tanh(z) if i<len(self.W)-1 else z)
        return a

    def update(self,activations,grad,lr):
        xp=self.xp; gw=[]; gb=[]
        for i in range(len(self.W)-1,-1,-1):
            gw.append(activations[i].T@grad); gb.append(grad.sum(axis=0))
            if i: grad=(grad@self.W[i].T)*(1-activations[i]**2)
        grads=gw[::-1]+gb[::-1]; self.step+=1
        for i,(p,g) in enumerate(zip(self.W+self.b,grads)):
            g=xp.clip(g,-5,5)
            self.m[i]=.9*self.m[i]+.1*g
            self.v[i]=.999*self.v[i]+.001*g*g
            p-=lr*(self.m[i]/(1-.9**self.step))/(xp.sqrt(self.v[i]/(1-.999**self.step))+1e-8)

    def predict(self,x):
        return to_host(self.forward(x)[-1])

    def encode(self,x,layer):
        if not 1<=layer<len(self.widths)-1: raise ValueError("invalid hidden layer")
        return to_host(self.forward(x)[layer])

    def state(self):
        d={"widths":np.asarray(self.widths)}
        d.update({f"w{i}":to_host(w) for i,w in enumerate(self.W)})
        d.update({f"b{i}":to_host(b) for i,b in enumerate(self.b)})
        return d

    @classmethod
    def restore(cls,data,device="cpu"):
        m=cls(data["widths"].tolist(),device=device)
        for i,(w,b) in enumerate(zip(m.W,m.b)):
            aa,bb=data[f"w{i}"],data[f"b{i}"]
            if aa.shape!=w.shape or bb.shape!=b.shape or not np.isfinite(aa).all() or not np.isfinite(bb).all():
                raise ValueError("bad model weights")
            w[:]=m.xp.asarray(aa); b[:]=m.xp.asarray(bb)
        return m
