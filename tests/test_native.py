import numpy as np
import pytest

from lsci_realtime import SpatialContrast, build_native


@pytest.fixture(scope="session")
def library(tmp_path_factory):
    return build_native(tmp_path_factory.mktemp("native"))


def direct_reference(raw, factor, sensor_max=4095):
    k=np.full(raw.shape,np.nan,dtype=np.float64)
    for y in range(4,raw.shape[0]-4):
        for x in range(4,raw.shape[1]-4):
            a=raw[y-3:y+4,x-3:x+4].astype(np.float64)
            z=a[(a>0)&(a<sensor_max)]
            if 0<raw[y,x]<sensor_max and len(z)>=40 and z.mean()>150:
                k[y,x]=z.std()/(z.mean()+1e-8)
    shape=(raw.shape[0]//factor,raw.shape[1]//factor)
    out=np.full(shape,np.nan,dtype=np.float32)
    for y in range(shape[0]):
        for x in range(shape[1]):
            z=k[y*factor:(y+1)*factor,x*factor:(x+1)*factor]
            z=z[np.isfinite(z)]
            if len(z)>=np.ceil(.8*factor*factor):out[y,x]=z.mean()
    return out


@pytest.mark.parametrize("factor",[1,2,4])
@pytest.mark.parametrize("threads",[1,2,4])
@pytest.mark.parametrize("backend",['pooled','spawn'])
def test_native_matches_direct_windows_and_thread_boundaries(library,factor,threads,backend):
    rng=np.random.default_rng(42)
    raw=rng.integers(1,4095,(48,64),dtype=np.uint16)
    raw[12:16,15:21]=4095;raw[30:33,22:29]=0;raw[22,33]=65535
    with SpatialContrast(raw.shape,factor=factor,threads=threads,library=library,backend=backend) as op:
        out=op(raw)
    np.testing.assert_allclose(out,direct_reference(raw,factor),rtol=3e-7,atol=2e-8,equal_nan=True)


@pytest.mark.parametrize("value",[0,100,1000,4095])
def test_constant_and_invalid_images(library,value):
    raw=np.full((32,32),value,np.uint16)
    out=SpatialContrast(raw.shape,factor=1,library=library)(raw)
    if value==1000:assert (out[4:-4,4:-4]==0).all()
    else:assert np.isnan(out).all()


def test_small_contrast_precision_and_owned_output(library):
    rng=np.random.default_rng(3);raw=rng.integers(2999,3002,(32,40),dtype=np.uint16)
    op=SpatialContrast(raw.shape,factor=1,library=library)
    first=op(raw);saved=first.copy();op(np.full_like(raw,1000))
    np.testing.assert_array_equal(first,saved)
    np.testing.assert_allclose(first,direct_reference(raw,1),rtol=3e-7,atol=2e-8,equal_nan=True)
    with pytest.raises(ValueError):op(raw[:,::-1])
    with pytest.raises(ValueError):op(raw.astype(np.float32))
    with pytest.raises(ValueError):SpatialContrast(raw.shape,sensor_max=65535,library=library)


def test_persistent_scratch_does_not_mix_frames_and_close_is_safe(library):
    rng=np.random.default_rng(16)
    sequence=[rng.integers(1,4095,(48,64),dtype=np.uint16) for _ in range(12)]
    with SpatialContrast((48,64),library=library) as pooled, SpatialContrast((48,64),library=library,backend='spawn') as spawn:
        for raw in sequence:
            np.testing.assert_array_equal(pooled(raw),spawn(raw))
    pooled.close()
    with pytest.raises(RuntimeError):pooled(sequence[0])
