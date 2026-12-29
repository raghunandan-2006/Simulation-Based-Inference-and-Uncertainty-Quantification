import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from inference_lab.simulator import simulate,features,forward,LOW,HIGH,SCENARIOS
from inference_lab.evaluation import conformal_radius,bounded_intervals,measures,wilson
from inference_lab.posterior import grid_posterior,abc_posterior
from inference_lab.cli import read_config,run

class CoreTests(unittest.TestCase):
    def test_simulator_reproducible_and_prior_bounded(self):
        t=np.linspace(0,5,10)
        for s in SCENARIOS:
            x,y=simulate(50,np.random.default_rng(25),t,s)
            a,b=simulate(50,np.random.default_rng(25),t,s)
            np.testing.assert_allclose(x,a,equal_nan=True);np.testing.assert_array_equal(y,b)
            self.assertTrue(np.all(y>=LOW) and np.all(y<=HIGH));self.assertTrue(np.isfinite(x[:,0]).all())
    def test_missing_features_include_mask(self):
        x=features(np.array([[0.,np.nan,2.]]))
        np.testing.assert_array_equal(x,[[0,0,2,1,0,1]])
    def test_forward_limit(self):
        theta=np.array([[1.5,2.]])
        np.testing.assert_allclose(forward(theta,np.array([0.,2.])),[[1.5,1.5/np.e]])
    def test_conformal_order_and_bounds(self):
        truth=np.array([[1.,1.],[1.2,1.3],[1.4,1.7],[1.6,2.]])
        pred=truth.copy();pred[:,0]+=[.1,.2,.3,.4];pred[:,1]+=[.1,.3,.2,.4]
        np.testing.assert_allclose(conformal_radius(truth,pred,.4),[.3,.3])
        lo,hi=bounded_intervals(pred,np.array([.4,.5]))
        self.assertTrue(np.all(lo>=LOW) and np.all(hi<=HIGH))
        self.assertTrue(all(r["coverage"]==1. for r in measures(truth,pred,lo,hi)))
    def test_small_calibration_conservative(self):
        self.assertTrue(np.isinf(conformal_radius(np.ones((2,2)),np.ones((2,2)),.1)).all())
    def test_posterior_normalization(self):
        t=np.linspace(0,5,10);x,y=simulate(100,np.random.default_rng(43),t)
        for sample,w in (grid_posterior(x[0],t),abc_posterior(x[0],x[1:],y[1:],10)):
            self.assertAlmostEqual(w.sum(),1.);self.assertTrue((w>=0).all());self.assertEqual(sample.shape[1],2)
    def test_wilson_interval(self):
        a,b=wilson(.9,100);self.assertLess(a,.9);self.assertGreater(b,.9)
    def test_invalid_config_rejected(self):
        cfg=json.loads(Path("configs/smoke.json").read_text());cfg["abc_k"]=cfg["n_library"]+1
        with tempfile.NamedTemporaryFile("w+",suffix=".json") as f:
            json.dump(cfg,f);f.flush()
            with self.assertRaises(ValueError):read_config(f.name)
    def test_smoke_run(self):
        cfg=read_config("configs/smoke.json")
        with tempfile.TemporaryDirectory() as d:
            m=run(cfg,d);self.assertEqual(m["prediction_rows"],80);self.assertTrue(Path(d,"manifest.json").is_file())
