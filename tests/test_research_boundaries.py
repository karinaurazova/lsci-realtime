"""Publication checks for integration boundaries absent in the local scripts."""
import cv2
import numpy as np
import pytest
from lsci_realtime.research import HybridTracker, VesselTracker, LocalDetector, SharedGateMemory
from lsci_realtime.research.evaluation import ema_scan, filtered, variance
from lsci_realtime.research.memory import matched_ema_tau


def textured():
    rng=np.random.default_rng(42)
    return (500+cv2.GaussianBlur(rng.normal(0,100,(128,128)).astype('f4'),(0,0),1.)).astype('f4')


@pytest.mark.parametrize('centers',[[],[[np.nan,20]],[[20,np.inf]],[20,20]])
def test_invalid_centers_fail_before_native_image_operations(centers):
    with pytest.raises(ValueError):VesselTracker(centers)


def test_reference_does_not_extrapolate_outside_image():
    with pytest.raises(ValueError):VesselTracker([[5,5]]).push(textured())


def test_reference_centers_are_owned():
    centers=np.array([[64.,64.]])
    op=HybridTracker(centers);centers[:]=0
    np.testing.assert_array_equal(op.centers,[[64.,64.]])
    assert op.push(textured()).valid[0]


def test_global_only_transport_is_explicitly_flagged():
    image=textured();op=HybridTracker([[64,64]])
    op.push(image);op.local.min_gap=2.  # Force ambiguity rejection locally.
    moved=cv2.warpAffine(image,np.array([[1,0,1.3],[0,1,-.6]],'f4'),(128,128),borderMode=cv2.BORDER_REFLECT)
    result=op.push(moved)
    assert result.valid[0] and result.model_only[0]
    np.testing.assert_allclose(result.centers[0],[65.3,63.4],atol=.25)


@pytest.mark.parametrize('settings',[dict(windows=()),dict(windows=(0,)),dict(windows=(1.5,)),dict(calibration=12,windows=(7,)),dict(calibration=25.5)])
def test_detector_settings_cannot_silently_prevent_calibration(settings):
    with pytest.raises(ValueError):LocalDetector(**settings)


def test_bad_gate_does_not_advance_filter_state():
    op=SharedGateMemory()
    with pytest.raises(ValueError):op.push([.05],0,dict(mix=[np.nan],reanchor=[False]))
    np.testing.assert_allclose(op.push([.05],0,dict(mix=[0],reanchor=[False])),[.05])


def test_vectorized_matcher_respects_nonuniform_time_qc_and_track_loss():
    rng=np.random.default_rng(42);n=180
    times=np.cumsum(rng.uniform(.035,.045,n));times[130:]+=.2
    data=dict(K=.05*np.exp(rng.normal(0,.01,(n,4))),times=times,reasons=['']*n)
    data['K'][120:123,1]=np.nan;data['reasons'][150]='brightness'
    gate=dict(mix=rng.uniform(0,.2,(n,4)),reanchor=np.zeros((n,4),bool))
    actual=variance(filtered(data,gate,1.,.12))
    np.testing.assert_allclose(ema_scan(data,gate,[.12])[0],actual,rtol=1e-12)


def test_analytic_integer_noise_match_has_the_correct_limit():
    tau,gain,dc=matched_ema_tau(order=1,tau=.12)
    np.testing.assert_allclose([tau,gain,dc],[.12,1/7,1.])
