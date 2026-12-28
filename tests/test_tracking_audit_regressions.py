"""Regressions reproduced by the independent tracking audit."""
import cv2
import numpy as np
import pytest
from lsci_realtime.research.tracking import VesselTracker,HybridTracker,sample_k,OFFSETS,TARGET


def textured(shape=(128,128)):
    rng=np.random.default_rng(42)
    return (500+cv2.GaussianBlur(rng.normal(0,100,shape).astype('f4'),(0,0),1.)).astype('f4')


@pytest.mark.parametrize('point',[[20,64],[107,64],[64,20],[64,107]])
@pytest.mark.parametrize('factory',[VesselTracker,HybridTracker])
def test_visible_static_template_remains_local_when_search_window_crosses_border(point,factory):
    image=textured();op=factory([point])
    assert op.push(image).valid[0]
    r=op.push(image)
    assert r.valid[0]
    assert r.model_only is None or not r.model_only[0]
    np.testing.assert_allclose(r.centers[0],point,atol=.2)


@pytest.mark.parametrize('fraction,invalid',[(1/32,True),(0,False)])
def test_invalid_corner_is_rejected_exactly_when_its_weight_is_nonzero(fraction,invalid):
    k=np.full((64,64),.05,'f4');k[33,33]=np.nan
    r=sample_k(k,[[32+fraction,32+fraction]])
    center=np.flatnonzero((OFFSETS[TARGET.ravel()]==0).all(axis=1))[0]
    assert bool(np.isnan(r['pixels'][0,center]))==invalid


@pytest.mark.parametrize('resolution',[128,256])
def test_euclidean_resize_roundtrip_preserves_native_grid_pixel_centers(monkeypatch,resolution):
    image=textured((512,512));op=HybridTracker([[256,256]],global_resolution=resolution);op.push(image)
    full=cv2.getRotationMatrix2D((255.5,255.5),3.,1.).astype('f4');full[:,2]+=[1.2,-.6]
    matrix=np.eye(3);matrix[:2]=full;scale=resolution/512
    resize=np.array([[scale,0,(scale-1)/2],[0,scale,(scale-1)/2],[0,0,1.]])
    small=(resize@matrix@np.linalg.inv(resize))[:2].astype('f4')
    answers=iter([small,cv2.invertAffineTransform(small)])
    monkeypatch.setattr(cv2,'findTransformECC',lambda *args,**kwargs:(.999,next(answers)))
    result=op.push(image)
    np.testing.assert_allclose(result.global_matrix,full,atol=2e-6)
