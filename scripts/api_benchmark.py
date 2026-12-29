"""Local HTTP load smoke; no production load or network exposure."""
import time,sys,json,subprocess,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import httpx
import numpy as np
import argparse
def run(module,endpoint,out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);port=18767 if module=="inference_lab" else 18768
    base="http://127.0.0.1:"+str(port)
    env=os.environ.copy();env.update(PYTHONPATH="src",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    log=out/"server.log"
    with log.open("w") as fh:
        proc=subprocess.Popen([sys.executable,"-m","uvicorn",module+".api:app","--host","127.0.0.1","--port",str(port),"--log-level","warning"],env=env,stdout=fh,stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=base,trust_env=False,timeout=20) as client:
                for _ in range(100):
                    if proc.poll() is not None:raise RuntimeError("server exited")
                    try:
                        if client.get("/health").status_code==200:break
                    except httpx.HTTPError:pass
                    time.sleep(.1)
                else:raise RuntimeError("server not ready")
                example=client.get("/v1/example").json()
                assert client.get("/").status_code==200 and client.get("/openapi.json").status_code==200
                assert client.post(endpoint,json={}).status_code==422
                assert client.post(endpoint,json=example).status_code==200
                def send(i):
                    start=time.perf_counter()
                    r=client.post(endpoint,json=example)
                    return {"status":r.status_code,"ms":(time.perf_counter()-start)*1000}
                results=[]
                for w in (1,workers):
                    a=time.perf_counter()
                    with ThreadPoolExecutor(max_workers=w) as pool: rows=list(pool.map(send,range(30)))
                    elapsed=time.perf_counter()-a
                    durations=[r["ms"] for r in rows]
                    results.append(dict(concurrency=w,requests=len(rows),successful=sum(r["status"]==200 for r in rows),status_codes={str(s):sum(r["status"]==s for r in rows) for s in {r["status"] for r in rows}},median_ms=float(np.median(durations)),p95_ms=float(np.quantile(durations,.95)),requests_per_sec=len(rows)/elapsed))
                assert all(r["successful"]==r["requests"] for r in results)
                (out/"http_load.json").write_text(json.dumps({"scope":"single local uvicorn process, example requests only","results":results},indent=2))
                print(json.dumps(results))
        finally:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--module",required=True);p.add_argument("--endpoint",required=True);p.add_argument("--out",required=True);p.add_argument("--workers",type=int,required=True);a=p.parse_args();run(a.module,a.endpoint,a.out,a.workers)
