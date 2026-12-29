"""Bounded, versioned HTTP inference API. No user-provided model deserialization."""
import os,time,threading
from pathlib import Path
from functools import lru_cache
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field,ConfigDict
import numpy as np
from .probabilistic import ProbabilisticRegressor
from .simulator import simulate,PARAMETERS
from .web_common import BodyLimit

app=FastAPI(title="Scientific Inference Lab",version="5.0.0",description="Experimental decay-parameter inference; intervals calibrated on known measurement mixtures.")
app.add_middleware(BodyLimit)
semaphore=threading.BoundedSemaphore(4)

class PredictionRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    observations:list[list[float|None]]=Field(min_length=1,max_length=512)
    adaptive:bool=True

@lru_cache(maxsize=1)
def model():
    return ProbabilisticRegressor.load(os.environ.get("INFERENCE_MODEL","v5_results/inference_model.npz"))

@app.get("/",response_class=HTMLResponse)
def home():return (Path(__file__).parent/"static/index.html").read_text()
@app.get("/health")
def health():
    try: m=model()
    except (OSError,ValueError):raise HTTPException(503,"model unavailable")
    return {"status":"ready","model_version":"5.0.0","n_time":m.n_time}
@app.get("/v1/example")
def example():
    m=model(); t=np.linspace(0,5,m.n_time); x,_=simulate(2,np.random.default_rng(230),t,"combined")
    return {"observations":[[None if not np.isfinite(v) else round(float(v),5) for v in row] for row in x],"adaptive":True}
@app.post("/v1/infer")
def infer(request:PredictionRequest):
    m=model();a=time.perf_counter()
    if any(len(r)!=m.n_time for r in request.observations):raise HTTPException(422,f"each observation requires {m.n_time} time points")
    x=np.asarray(request.observations,dtype=float)
    if not np.all(np.isfinite(x).any(axis=1)) or np.any(np.abs(x[np.isfinite(x)])>100):raise HTTPException(422,"each row needs at least one finite measurement; magnitude must be at most 100")
    if not semaphore.acquire(blocking=False):raise HTTPException(503,"capacity reached; retry later")
    try:p,lo,hi=m.intervals(x,request.adaptive)
    finally:semaphore.release()
    return {"parameter_names":list(PARAMETERS),"predictions":p.tolist(),"lower":lo.tolist(),"upper":hi.tolist(),"elapsed_ms":round((time.perf_counter()-a)*1000,3),"model_version":"5.0.0","nominal_coverage":.90,"warning":"Coverage is not guaranteed under distribution shift or on real astronomical data."}
