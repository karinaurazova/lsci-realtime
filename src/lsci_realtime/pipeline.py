"""Single-consumer RAW-to-map pipeline with provisional artifact warnings."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .native import SpatialContrast
from .stream import CausalMedian3, FilterResult
from .visualization import flow_index, rainbow
from .experimental import ChangeAwareEMA


@dataclass(frozen=True)
class Config:
    fps: float = 25.
    factor: int = 4
    threads: int = 2
    sensor_max: int = 4095
    mean_floor: float = 150.
    preview: str = "as3"
    colour_upper: float = 2000.
    motion_threshold_px: float = 4.
    phase_response_min: float = .5
    brightness_change_fraction: float = .05
    native_backend: str = 'pooled'


@dataclass(frozen=True)
class Quality:
    flags: tuple[str, ...]
    motion_px: float
    phase_response: float
    mean_intensity_proxy: float
    brightness_change_fraction: float


@dataclass(frozen=True)
class Result:
    timestamp: float
    frame_id: int | None
    k_current: np.ndarray
    k_preview: np.ndarray
    bfi_current: np.ndarray
    bfi_preview: np.ndarray
    rgb: np.ndarray
    quality: Quality
    history_frames: int
    history_span_s: float
    reset_reason: str


class Pipeline:
    """Process in acquisition order. Keep current numerical output separate.

    QC measures image-derived proxies, not verified physical corrections.
    Call from one processing consumer. A camera adapter and a GUI are external.
    """
    def __init__(self, shape: tuple[int, int], config: Config | None = None, *, library=None):
        self.config = c = config or Config()
        if c.preview not in ("as3", "instant", "adaptive"):
            raise ValueError("preview must be 'as3', 'instant' or experimental 'adaptive'.")
        if (not np.isfinite(c.colour_upper) or c.colour_upper <= 0
                or not np.isfinite(c.motion_threshold_px) or c.motion_threshold_px < 0
                or not 0 <= c.phase_response_min <= 1
                or not np.isfinite(c.brightness_change_fraction) or c.brightness_change_fraction < 0):
            raise ValueError("Invalid colour or QC settings.")
        self.spatial = SpatialContrast(shape, factor=c.factor, threads=c.threads,
                                       mean_floor=c.mean_floor, sensor_max=c.sensor_max, library=library,
                                       backend=c.native_backend)
        self.filter = ChangeAwareEMA(c.fps) if c.preview=='adaptive' else CausalMedian3(c.fps)
        self._timestamp = None
        self._frame_id = None
        self._thumbnail = None
        self._brightness = None
        self._hann = cv2.createHanningWindow((256,256), cv2.CV_32F)

    def process(self, raw: np.ndarray, timestamp: float, frame_id: int | None = None,
                *, reset_preview_reason: str = '') -> Result:
        ts = float(timestamp)
        if not np.isfinite(ts) or (self._timestamp is not None and ts <= self._timestamp):
            raise ValueError("Finite, strictly increasing timestamps required.")
        if frame_id is not None and (not isinstance(frame_id, int)
                or (self._frame_id is not None and frame_id <= self._frame_id)):
            raise ValueError("Frame IDs must be strictly increasing integers.")
        k = self.spatial(raw)
        thumb = cv2.GaussianBlur(cv2.resize(raw,(256,256),interpolation=cv2.INTER_AREA).astype(np.float32), (0,0), 1.)
        brightness = float(thumb.mean())
        motion, response = 0., 1.
        flags = [reset_preview_reason] if reset_preview_reason else []
        if self._thumbnail is not None:
            # Copies protect retained state from OpenCV's window multiplication.
            delta, response = cv2.phaseCorrelate(self._thumbnail.copy(), thumb.copy(), self._hann)
            motion = float(np.hypot(delta[0]*raw.shape[1]/256, delta[1]*raw.shape[0]/256))
            if motion > self.config.motion_threshold_px or response < self.config.phase_response_min:
                flags.append("motion_proxy")
        change = (brightness/self._brightness-1.) if self._brightness else 0.
        if abs(change) > self.config.brightness_change_fraction:
            flags.append("brightness_proxy")
        if self._timestamp is not None and ts-self._timestamp > 1.5/self.config.fps:
            flags.append("timestamp_gap")
        if frame_id is not None and self._frame_id is not None and frame_id != self._frame_id+1:
            flags.append("frame_id_gap")
        if not np.isfinite(k).any():
            flags.append("no_valid_K")
        filtered = (self.filter.push(k, ts, ";".join(flags)) if self.config.preview != 'instant'
                    else FilterResult(k.copy(),1,0.,';'.join(flags)))
        preview = filtered.k
        current_index, preview_index = flow_index(k), flow_index(preview)
        result = Result(ts, frame_id, k, preview, current_index, preview_index,
                        rainbow(preview_index,self.config.colour_upper),
                        Quality(tuple(flags),motion,float(response),brightness,change),
                        filtered.frames,filtered.history_span_s,filtered.reset_reason)
        self._timestamp, self._frame_id = ts, frame_id
        self._thumbnail, self._brightness = thumb, brightness
        return result

    def close(self):
        self.spatial.close()

    def __enter__(self):return self

    def __exit__(self,*exc):self.close()
