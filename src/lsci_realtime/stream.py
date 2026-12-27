"""Causal filtering and a one-frame application queue."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Frame:
    raw: np.ndarray
    timestamp: float
    frame_id: int
    host_received_at: float | None = None


class LatestFrameSlot:
    """Own one pending frame; count replacements instead of growing backlog.

    Camera buffers are copied at publication. The camera SDK's own queues still
    need configuration and independent overflow monitoring.
    """
    def __init__(self, *, clock=perf_counter):
        self._lock = Lock()
        self._pending: Frame | None = None
        self._overwritten = 0
        self._clock=clock

    @property
    def overwritten(self) -> int:
        with self._lock:
            return self._overwritten

    @property
    def depth(self) -> int:
        with self._lock:
            return int(self._pending is not None)

    def publish(self, raw: np.ndarray, timestamp: float, frame_id: int) -> None:
        if not np.isfinite(timestamp):
            raise ValueError("Timestamp must be finite.")
        received=self._clock()
        owned = Frame(np.array(raw, copy=True, order="C"), float(timestamp), int(frame_id),received)
        with self._lock:
            if self._pending is not None:
                self._overwritten += 1
            self._pending = owned

    def take(self) -> Frame | None:
        with self._lock:
            frame, self._pending = self._pending, None
        return frame


@dataclass(frozen=True)
class FilterResult:
    k: np.ndarray
    frames: int
    history_span_s: float
    reset_reason: str


class CausalMedian3:
    """Current and previous two K maps; warmup falls back to current K.

    Incomplete per-pixel history also falls back to current K. A current NaN is
    never repaired from old data. A gap or a supplied warning resets history.
    A sustained step is delayed one frame; a one-frame event can be suppressed.
    """
    def __init__(self, fps: float = 25.):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive.")
        self.dt = 1. / fps
        self.maps: deque[np.ndarray] = deque(maxlen=3)
        self.times: deque[float] = deque(maxlen=3)
        self.previous: float | None = None

    def push(self, k: np.ndarray, timestamp: float, reset_reason: str = "") -> FilterResult:
        ts = float(timestamp)
        if not np.isfinite(ts) or (self.previous is not None and ts <= self.previous):
            raise ValueError("Finite, strictly increasing timestamps required.")
        if self.maps and k.shape != self.maps[-1].shape:
            raise ValueError("Map shape cannot change within a stream.")
        if self.previous is not None and ts-self.previous > 1.5*self.dt:
            reset_reason = ";".join(dict.fromkeys(filter(None, ["timestamp_gap", *reset_reason.split(';')])))
        if reset_reason:
            self.maps.clear()
            self.times.clear()
        self.previous = ts
        self.maps.append(np.asarray(k, dtype=np.float32).copy())
        self.times.append(ts)
        out = self.maps[-1].copy()
        if len(self.maps) == 3:
            a, b, c = self.maps
            valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
            median = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
            out[valid] = median[valid]
        return FilterResult(out, len(self.maps), ts-self.times[0], reset_reason)
