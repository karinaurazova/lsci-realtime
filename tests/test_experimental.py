import numpy as np
import pytest
from lsci_realtime.experimental import ChangeAwareEMA


def test_spatially_supported_one_frame_change_is_not_delayed():
    op=ChangeAwareEMA();base=np.full((24,24),.06,np.float32)
    for i in range(10):op.push(base,i/25)
    event=base.copy();event[8:16,8:16]=.04
    out=op.push(event,.4)
    np.testing.assert_allclose(out.k[10:14,10:14],.04,rtol=1e-6)
    assert op.last_change_fraction>0
    # A missing current pixel is never filled from the state.
    event[12,12]=np.nan
    assert np.isnan(op.push(event,.44).k[12,12])


def test_isolated_outlier_is_suppressed_but_this_is_not_physical_classification():
    op=ChangeAwareEMA();base=np.full((24,24),.06,np.float32)
    for i in range(10):op.push(base,i/25)
    event=base.copy();event[12,12]=.03
    out=op.push(event,.4)
    assert out.k[12,12]>.05
    assert op.last_change_fraction==0


def test_adaptive_causality_and_resets():
    rng=np.random.default_rng(42)
    seq=[(.06*np.exp(rng.normal(0,.02,(16,16)))).astype(np.float32) for _ in range(15)]
    a=ChangeAwareEMA();full=[a.push(k,i/25).k for i,k in enumerate(seq)]
    b=ChangeAwareEMA();prefix=[b.push(k,i/25).k for i,k in enumerate(seq[:8])]
    for x,y in zip(full,prefix):np.testing.assert_array_equal(x,y)
    reset=a.push(seq[0],1.,'motion_proxy')
    assert reset.frames==1
    np.testing.assert_array_equal(reset.k,seq[0])
    with pytest.raises(ValueError):a.push(seq[0],1.)


def test_static_noise_reduction_without_spatial_structure_reconstruction():
    rng=np.random.default_rng(31);op=ChangeAwareEMA()
    raw=[];filtered=[]
    for i in range(150):
        k=(.06*np.exp(rng.normal(0,.03,(24,24)))).astype(np.float32)
        out=op.push(k,i/25)
        if i>=50:raw.append(k);filtered.append(out.k)
    assert np.std(filtered)<.7*np.std(raw)


def test_isolated_noisy_outlier_does_not_dominate_the_change_detector():
    rng=np.random.default_rng(20261222);op=ChangeAwareEMA()
    for i in range(100):
        k=(.07*np.exp(rng.normal(0,.03,(32,32)))).astype(np.float32)
        if i==99:k[16,16]*=.3
        out=op.push(k,i/25)
    assert out.k[16,16]>.06
    maps=op.diagnostics();assert not maps['supported_change_mask'][16,16]
    maps['supported_change_mask'][:]=True
    assert not op.diagnostics()['supported_change_mask'][16,16]
