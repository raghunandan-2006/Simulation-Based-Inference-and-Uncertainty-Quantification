import os,tempfile,unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from inference_lab.neural import DenseNet
from inference_lab.probabilistic import ProbabilisticRegressor
from inference_lab.simulator import mixed
from inference_lab.tracking import register,verify
from inference_lab.api import app,model

class V5Tests(unittest.TestCase):
    def test_training_and_portable_model(self):
        t=np.linspace(0,5,24);x,y=mixed(200,np.random.default_rng(2),t)
        xc,yc=mixed(100,np.random.default_rng(3),t);m=ProbabilisticRegressor(24,7)
        losses=m.fit(x,y,epochs=3);self.assertTrue(np.isfinite(losses).all());m.calibrate(xc,yc)
        p,lo,hi=m.intervals(xc);self.assertTrue(np.all(lo<=p) and np.all(p<=hi))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.npz";m.save(path);m2=ProbabilisticRegressor.load(path)
            self.assertTrue(np.allclose(m2.predict(xc)[0],p))
    def test_network_learns_simple_task(self):
        x=np.linspace(-1,1,100).reshape(-1,1); y=2*x;net=DenseNet([1,8,1],seed=4)
        start=np.mean((net.predict(x)-y)**2)
        for i in range(100):
            a=net.forward(x);net.update(a,2*(a[-1]-y)/len(y),.01)
        self.assertLess(np.mean((net.predict(x)-y)**2),start*.1)
    def test_manifest_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.txt";p.write_text("a");register(d,"test",{},{});self.assertTrue(verify(d));p.write_text("b");self.assertFalse(verify(d))
    def test_api(self):
        c=TestClient(app);self.assertEqual(c.get("/health").status_code,200);self.assertEqual(c.get("/").status_code,200)
        ex=c.get("/v1/example").json();r=c.post("/v1/infer",json=ex)
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(len(r.json()["predictions"]),2)
        self.assertEqual(c.post("/v1/infer",json={"observations":[[None]*24]}).status_code,422)
        self.assertEqual(c.post("/v1/infer",json={"observations":[[1]]}).status_code,422)
        self.assertEqual(c.post("/v1/infer",content=b"["*2100000).status_code,413)
