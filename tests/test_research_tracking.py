import cv2
import numpy as np
from lsci_realtime.research.tracking import VesselTracker,HybridTracker,sample_k


def scene():
    rng=np.random.default_rng(42)
    return (500+cv2.GaussianBlur(rng.normal(0,100,(128,128)).astype('f4'),(0,0),1.)).astype('f4')


def test_translation_and_photometric_scale_are_tracked():
    raw=scene();op=VesselTracker([[64,64]])
    assert op.push(raw).valid[0]
    for dx,dy in [(.5,-.4),(1.2,.7),(2.3,-1.1)]:
        moved=cv2.warpAffine(raw,np.array([[1,0,dx],[0,1,dy]],'f4'),(128,128),borderMode=cv2.BORDER_REFLECT)
        result=op.push(moved*1.1+20)
        assert result.valid[0]
        np.testing.assert_allclose(result.centers[0],[64+dx,64+dy],atol=.2)


def test_texture_loss_does_not_repeat_old_position():
    op=VesselTracker([[64,64]]);op.push(scene())
    result=op.push(np.full((128,128),500.,'f4'))
    assert not result.valid[0] and np.isnan(result.centers[0]).all()


def test_tracking_is_causal():
    raw=scene();seq=[cv2.warpAffine(raw,np.array([[1,0,i*.1],[0,1,0]],'f4'),(128,128),borderMode=cv2.BORDER_REFLECT) for i in range(8)]
    a=VesselTracker([[64,64]]);b=VesselTracker([[64,64]])
    all=[a.push(v).centers for v in seq];prefix=[b.push(v).centers for v in seq[:5]]
    np.testing.assert_array_equal(all[:5],prefix)


def test_k_interpolation_does_not_fill_invalid_or_outside_samples():
    k=np.full((64,64),.05,'f4')
    r=sample_k(k,[[32.25,32.5]])
    np.testing.assert_allclose(r['K'],[.05])
    k[29:36,29:36]=np.nan
    assert np.isnan(sample_k(k,[[32.25,32.5]])['K'][0])
    assert np.isnan(sample_k(k,[[np.nan,np.nan]])['K'][0])


def test_hybrid_global_transform_has_correct_direction():
    raw=scene();op=HybridTracker([[64,64]])
    op.push(raw)
    delta=np.array([1.3,-.6]);m=np.array([[1,0,delta[0]],[0,1,delta[1]]],'f4')
    result=op.push(cv2.warpAffine(raw,m,(128,128),borderMode=cv2.BORDER_REFLECT))
    assert result.valid[0]
    point=result.global_matrix[:,:2]@np.array([64,64])+result.global_matrix[:,2]
    np.testing.assert_allclose(point,64+delta,atol=.25)
