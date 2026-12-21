"""Uncalibrated flow proxy and a fixed numerical display scale."""
import cv2
import numpy as np

_JET_RGB=cv2.applyColorMap(np.arange(256,dtype=np.uint8)[:,None],cv2.COLORMAP_JET)[:,0,::-1].copy()
_JET_RGB.flags.writeable=False
_JET_CHANNELS=tuple(_JET_RGB[:,i].copy() for i in range(3))

def flow_index(k: np.ndarray) -> np.ndarray:
    """1/(K²+1e-8), not velocity or baseline-normalised blood flow."""
    k = np.asarray(k, dtype=np.float32)
    valid = np.isfinite(k) & (k > 0)
    out = np.full(k.shape, np.nan, dtype=np.float32)
    np.divide(1., k*k+1e-8, out=out, where=valid)
    return out


def rainbow(index: np.ndarray, upper: float = 2000.) -> np.ndarray:
    """Return RGB; invalid data are black, valid low values are blue."""
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("upper must be finite and positive.")
    valid = np.isfinite(index) & (index >= 0)
    scaled = np.where(valid, np.clip(index/upper, 0., 1.), 0.)
    lut_index = np.rint(255*scaled).astype(np.uint8)
    rgb = cv2.merge([cv2.LUT(lut_index,channel) for channel in _JET_CHANNELS])
    return cv2.bitwise_and(rgb,rgb,mask=valid.view(np.uint8))
