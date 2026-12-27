import numpy as np
import pytest
from lsci_realtime.research.detector import LocalDetector,SharedGateMemory


def warmed():
    op=LocalDetector(threshold=3.)
    a=np.full((2,3,2),.07)
    for i in range(35):op.push(a,i/25)
    return op,a


def test_local_event_is_supported_without_whole_roi_change():
    op,a=warmed();a[0,:,0]*=.9
    gate=op.push(a,1.4)
    assert gate['mix'][0]>.9 and gate['mix'][1]==0
    assert gate['detected'][0]


def test_common_mode_cancels_but_this_is_not_physical_artifact_correction():
    op,a=warmed();gate=op.push(a*.8,1.4)
    assert not gate['detected'].any()


def test_single_group_outlier_and_raw_gate_do_not_trigger():
    op,a=warmed();a[0,0,0]*=.3
    gate=op.push(a,1.4)
    assert not gate['detected'][0]
    op,a=warmed();a[0,:,0]*=.9
    assert not op.push(a,1.4,allow_fast=[False,True])['detected'][0]


def test_causality_and_missing_data_reset():
    rng=np.random.default_rng(42);a=.07*np.exp(rng.normal(0,.01,(60,2,3,2)))
    first=LocalDetector();second=LocalDetector();all_scores=[];prefix=[]
    for i,v in enumerate(a):all_scores.append(first.push(v,i/25)['score'])
    for i,v in enumerate(a[:40]):prefix.append(second.push(v,i/25)['score'])
    np.testing.assert_array_equal(all_scores[:40],prefix)
    a[0,0,0,0]=np.nan
    assert not second.push(a[0],1.6)['ready'][0]
    assert not second.push(a[1],1.64,'motion_proxy')['detected'].any()
    with pytest.raises(ValueError):second.push(a[1],1.64)


def test_shared_gate_memories_preserve_constants_and_missing_current():
    for order in [.5,1.]:
        op=SharedGateMemory(order=order)
        for i in range(50):
            gate=dict(mix=np.array([0.,.95]),reanchor=np.array([False,True]))
            np.testing.assert_allclose(op.push([.05,.07],i/25,gate),[.05,.07],atol=1e-14)
        assert np.isnan(op.push([np.nan,.07],2.,gate)[0])
