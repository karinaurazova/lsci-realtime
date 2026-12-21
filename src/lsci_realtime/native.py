"""Build and call the bounded-memory C++ spatial operator."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Lock
import weakref

import numpy as np


def build_native(directory: str | Path | None = None) -> Path:
    """Compile the packaged source on macOS/Linux; no prebuilt binaries shipped."""
    if sys.platform not in ("darwin", "linux"):
        raise RuntimeError("The build helper currently supports macOS and Linux.")
    source = Path(__file__).parent / "cpp" / "spatial.cpp"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    fingerprint = hashlib.sha256(source.read_bytes() + platform.machine().encode()).hexdigest()[:16]
    root = Path(directory) if directory else Path(os.environ.get(
        "LSCI_REALTIME_CACHE", str(Path.home() / ".cache" / "lsci-realtime"))) / fingerprint
    root.mkdir(parents=True, exist_ok=True)
    library = root.resolve() / ("liblsci_native" + suffix)
    stamp = root / "source.sha256"
    if library.is_file() and stamp.is_file() and stamp.read_text() == fingerprint:
        return library
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("A C++17 compiler is required: install Xcode Command Line Tools or g++.")
    temporary = library.with_name(library.name + f".{os.getpid()}.tmp")
    flags = ["-O3", "-std=c++17", "-pthread"]
    flags += ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    try:
        subprocess.run([compiler, *flags, str(source), "-o", str(temporary)], check=True,
                       capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Native compilation failed:\n{exc.stderr}") from exc
    os.replace(temporary, library)
    stamp.write_text(fingerprint)
    return library


class SpatialContrast:
    """Dense native K7 followed by area reduction of formed K, never of RAW.

    Every native centre is evaluated, excluding a four-pixel border. The output
    is float32 with NaN for insufficient coverage. The default return is owned;
    copy=False exposes a reused buffer and is intended for a single consumer.
    """
    def __init__(self, shape: tuple[int, int], *, factor: int = 4, threads: int = 2,
                 mean_floor: float = 150., sensor_max: int = 4095,
                 library: str | Path | None = None, backend: str = 'pooled'):
        if (len(shape) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in shape)
                or min(shape) < 8 or factor not in (1, 2, 4) or threads not in (1, 2, 4)
                or any(x % factor for x in shape)):
            raise ValueError("Use a 2D integer shape >=8 divisible by factor; factor/threads in 1,2,4.")
        if not isinstance(sensor_max, int) or not 1 < sensor_max <= 4095:
            raise ValueError("sensor_max must be an integer in 2..4095 (12-bit operator).")
        if not np.isfinite(mean_floor) or not 0 <= mean_floor < sensor_max:
            raise ValueError("mean_floor must be finite and in [0, sensor_max).")
        if backend not in ('pooled','spawn'):
            raise ValueError("backend must be 'pooled' or 'spawn'.")
        self.shape = tuple(int(x) for x in shape)
        self.factor, self.threads = factor, threads
        self.mean_floor, self.sensor_max = float(mean_floor), sensor_max
        self.output = np.empty(tuple(x // factor for x in self.shape), dtype=np.float32)
        self.lock = Lock()
        self.backend=backend
        self._closed=False
        path = library or os.environ.get("LSCI_NATIVE_LIBRARY") or build_native()
        self.library = ctypes.CDLL(str(path))
        self.fn = self.library.lsci_compute
        self.fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
        self.fn.restype = ctypes.c_int
        self._context=None
        if backend=='pooled':
            create=self.library.lsci_create
            create.argtypes=[ctypes.c_int]*4+[ctypes.c_double,ctypes.c_int]
            create.restype=ctypes.c_void_p
            self._context=create(*self.shape,self.factor,self.sensor_max,self.mean_floor,self.threads)
            if not self._context:
                raise RuntimeError('Could not allocate the native worker context.')
            destroy=self.library.lsci_destroy
            destroy.argtypes=[ctypes.c_void_p];destroy.restype=None
            self._finalizer=weakref.finalize(self,destroy,self._context)
            self._process=self.library.lsci_process
            self._process.argtypes=[ctypes.c_void_p]*3;self._process.restype=ctypes.c_int

    def __call__(self, raw: np.ndarray, *, copy: bool = True) -> np.ndarray:
        if (not isinstance(raw, np.ndarray) or raw.shape != self.shape
                or raw.dtype != np.uint16 or not raw.flags.c_contiguous):
            raise ValueError("Expected a C-contiguous native uint16 frame of the configured shape.")
        with self.lock:
            if self._closed:
                raise RuntimeError('SpatialContrast has been closed.')
            status = (self._process(self._context,raw.ctypes.data,self.output.ctypes.data)
                      if self.backend=='pooled' else self.fn(raw.ctypes.data,*self.shape,self.factor,
                          self.sensor_max,self.mean_floor,self.threads,self.output.ctypes.data))
            if status:
                raise RuntimeError(f"Native spatial computation failed (status {status}).")
            return self.output.copy() if copy else self.output

    def close(self):
        """Release persistent workers after the last in-flight call finishes."""
        with self.lock:
            if not self._closed:
                if self._context:self._finalizer()
                self._closed=True

    def __enter__(self):return self

    def __exit__(self,*exc):self.close()
