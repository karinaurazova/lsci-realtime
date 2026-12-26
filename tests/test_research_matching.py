import numpy as np
from lsci_realtime.research.evaluation import ema_scan,filtered,variance as log_variance,match_ema


def input_data():
    rng=np.random.default_rng(42)
    x=.05*np.exp(rng.normal(0,.02,(180,4)))
    mix=rng.uniform(0,.15,x.shape);mix[:25]=0
    gate=dict(mix=mix,reanchor=mix>.14)
    return dict(K=x,times=np.arange(180)/25,reasons=['']*180),gate


def test_vectorized_ema_calibrator_agrees_with_actual_memory():
    d,g=input_data()
    actual=log_variance(filtered(d,g,1.,.12))
    np.testing.assert_allclose(ema_scan(d,g,[.12])[0],actual,rtol=1e-12)


def test_noise_matching_recovers_known_time_scale_without_event_data():
    d,g=input_data();target=log_variance(filtered(d,g,1.,.12))
    tau,ratio=match_ema(d,g,target)
    assert abs(tau-.12)<1e-4
    assert abs(ratio-1)<1e-3
