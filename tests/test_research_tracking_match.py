import numpy as np
from lsci_realtime.research.evaluation import ema_scan,variance
from lsci_realtime.research.evaluation import filtered


def test_post_tracking_calibrator_matches_actual_ema_even_with_track_losses():
    rng=np.random.default_rng(42);x=.05*np.exp(rng.normal(0,.01,(180,4)))
    x[125:129,1]=np.nan
    gate=dict(mix=np.zeros_like(x),reanchor=np.zeros_like(x,dtype=bool))
    d=dict(K=x,times=np.arange(180)/25,reasons=['']*180)
    actual=variance(filtered(d,gate,1.,.12))
    np.testing.assert_allclose(ema_scan(d,gate,[.12])[0],actual,rtol=1e-12)
