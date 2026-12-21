import numpy as np
import pytest

from lsci_realtime import Config, Pipeline


def test_pipeline_owns_outputs_and_preserves_current_measurement():
    rng=np.random.default_rng(7)
    a=np.clip(rng.normal(1000,50,(64,64)),1,4094).astype(np.uint16)
    b=np.clip(rng.normal(1000,150,(64,64)),1,4094).astype(np.uint16)
    p=Pipeline(a.shape,Config(motion_threshold_px=1e6,phase_response_min=0,brightness_change_fraction=100))
    r0=p.process(a,0.,0);saved=r0.k_current.copy()
    p.process(a,.04,1);r2=p.process(b,.08,2)
    np.testing.assert_array_equal(r0.k_current,saved)
    assert r2.history_frames==3
    assert np.nanmean(r2.k_current)>np.nanmean(r2.k_preview)
    assert p.process(a,.2,5).history_frames==1
    with pytest.raises(ValueError):p.process(a,.2,6)
    with pytest.raises(ValueError):p.process(a,.24,5)


def test_instant_preview_does_not_temporally_filter():
    rng=np.random.default_rng(8);raw=rng.integers(500,1500,(32,32),dtype=np.uint16)
    p=Pipeline(raw.shape,Config(preview='instant'))
    for i in range(4):
        r=p.process(raw,i/25,i)
        np.testing.assert_array_equal(r.k_current,r.k_preview)


def test_preview_choice_preserves_the_current_measurement_and_close():
    rng=np.random.default_rng(42);raw=rng.integers(500,1500,(32,32),dtype=np.uint16)
    current=[]
    for mode in ['instant','as3','adaptive']:
        with Pipeline(raw.shape,Config(preview=mode)) as engine:
            for i in range(3):result=engine.process(raw,i/25,i)
            current.append(result.k_current)
        with pytest.raises(RuntimeError):engine.process(raw,.12,3)
    for value in current[1:]:np.testing.assert_array_equal(value,current[0])
