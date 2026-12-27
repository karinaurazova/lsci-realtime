import numpy as np
import pytest

from lsci_realtime import CausalMedian3, LatestFrameSlot, flow_index, rainbow


def test_causality_step_delay_and_one_frame_event():
    seq=[np.full((2,2),.08 if i<6 else .04,np.float32) for i in range(12)]
    a=CausalMedian3();full=[a.push(k,i/25).k for i,k in enumerate(seq)]
    b=CausalMedian3();prefix=[b.push(k,i/25).k for i,k in enumerate(seq[:8])]
    for x,y in zip(full,prefix):np.testing.assert_array_equal(x,y)
    assert next(i for i,k in enumerate(full) if k.mean()<.06)==7
    c=CausalMedian3();values=[]
    for i in range(9):values.append(c.push(np.array([[.03 if i==4 else .06]],np.float32),i/25).k.item())
    assert np.isclose(values[4],.06)


def test_gap_artifact_missing_and_timestamp_rules():
    op=CausalMedian3()
    for i in range(3):op.push(np.full((2,2),.05,np.float32),i/25)
    out=op.push(np.full((2,2),.08,np.float32),.4)
    assert out.frames==1 and 'timestamp_gap' in out.reset_reason
    assert np.isclose(out.k,.08).all()
    k=np.full((2,2),.06,np.float32);k[0,0]=np.nan
    assert np.isnan(op.push(k,.44).k[0,0])
    with pytest.raises(ValueError):op.push(k,.44)
    assert op.push(k,.48,'motion_proxy').frames==1


def test_latest_slot_has_bounded_backlog_and_owns_sdk_buffer():
    slot=LatestFrameSlot();raw=np.ones((4,4),np.uint16)
    for i in range(100):slot.publish(raw,i/25,i)
    raw.fill(0)
    assert slot.depth==1 and slot.overwritten==99
    packet=slot.take()
    assert packet.frame_id==99 and packet.raw.min()==1 and slot.depth==0
    assert slot.take() is None


def test_proxy_and_fixed_rgb_lookup():
    k=np.array([[.02,.04,np.nan,0]],np.float32)
    index=flow_index(k)
    np.testing.assert_allclose(index[0,:2],1/(k[0,:2]**2+1e-8))
    assert np.isnan(index[0,2:]).all()
    rgb=rainbow(index)
    assert rgb.dtype==np.uint8 and rgb.shape==(1,4,3)
    assert not rgb[0,2:].any()


def test_cached_palette_preserves_exact_display_colours():
    import cv2
    rng=np.random.default_rng(23)
    a=rng.uniform(-100,3000,(128,256)).astype(np.float32)
    a[0,:3]=[np.nan,np.inf,-np.inf]
    valid=np.isfinite(a)&(a>=0)
    gray=np.rint(255*np.where(valid,np.clip(a/2000.,0.,1.),0.)).astype(np.uint8)
    legacy=cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
    legacy[~valid]=0
    np.testing.assert_array_equal(rainbow(a),legacy)
