# LSCI Realtime

A causal CPU processing pipeline for **laser speckle contrast imaging**, with a
**25 frames/s target** and a native **2048 × 2048** input grid.

The core computes spatial speckle contrast in every native 7 × 7 window using a
seven-row ring of running moments. It immediately aggregates the **formed K
values**, producing a 512 × 512 map without resizing or denoising the RAW speckle
image. An optional causal median of three K maps stabilizes the preview.

**Development candidate (0.2.0a1):** persistent workers, reusable scratch memory,
pixel-exact cached colour lookup and an explicit host-age deadline policy.
An opt-in adaptive preview is evaluated separately. The
[2026-12-21 experiment report](docs/EXPERIMENTS_2026-12-21.md) includes matched
timing, contention trials, lost-frame counters and negative results.

**New ROI research:** anatomical tracking on a separate intensity image,
coordinate sampling of already formed K, and fractional-memory versus EMA
comparison at matched residual noise. See the [2026-12-24 research report](docs/MOTION_MEMORY_2026-12-24.md),
[API example](examples/tracked_roi.py) and standalone
[procedural-anatomy validator](tools/validate_motion_memory.py). This opt-in
module does not change the default preview. Small-vessel improvement in the
recordings and hard real-time performance remain unconfirmed.

**Status:** an experimental compute prototype. File replay and numerical checks
have been performed. A live camera SDK, display-latency measurement, validated
artifact compensation, and physiological calibration remain future work.

![Processed LSCI examples with a common numerical colour scale](docs/media/gallery.png)

*Offline illustrations from three recordings: reference, low signal, and
motion/illumination stress. These use an aligned 21-frame K aggregate, so their
appearance is not a claim about the three-frame streaming preview. The stress
image contains an unidentified bright/granular region; its blue colour must not
be interpreted as verified low perfusion.*

## Short preview

![Two-second causal preview](docs/media/causal-preview-2s.gif)

[Open the two-second MP4](docs/media/causal-preview-2s.mp4). This is a reduced
preview of causal AS3 processing applied to **previously computed K maps**. The
MP4 plays at 25 fps; the lightweight GIF samples it at 10 fps. Neither includes
camera acquisition or proves camera-to-screen latency. Full recordings and RAW
data are deliberately excluded.

## Quick start

Requirements: **Python 3.11+**, a **C++17 compiler**, and macOS or Linux.
On macOS, install Xcode Command Line Tools if `c++` is unavailable. On Linux,
install the distribution's C++ build tools. Windows is not yet a tested target.

```bash
git clone https://github.com/karinaurazova/lsci-realtime.git
cd lsci-realtime
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev,tiff]'
python -m lsci_realtime build
python -m pytest -q
python -m lsci_realtime demo --height 512 --width 512
```

The demo generates a **synthetic input for a software smoke test**, not simulated
physiological ground truth. Outputs go to the ignored `outputs/` directory.
The native library is built from packaged source and cached outside the repo.
Set `LSCI_REALTIME_CACHE` to choose a writable cache, `CXX` to choose a compiler,
or `LSCI_NATIVE_LIBRARY` to use an explicitly built library.

## Processing path

```mermaid
flowchart LR
    A[Native uint16 RAW] --> B[Masked spatial K7]
    B --> C[Area mean of formed K]
    C --> D[Current K and index]
    C --> E[AS3 or experimental adaptive preview]
    E --> F[Preview index and fixed colour scale]
    A --> Q[Motion and brightness proxies]
    Q -->|warning: reset history| E
```

The current numerical map remains available separately from the smoothed
preview. RAW intensities are not registered, resized, contrast-enhanced, or
temporally averaged before spatial statistics are computed.

### Spatial estimator and validity

For valid samples in a 7 × 7 window, the operator evaluates population standard
deviation divided by mean intensity. With sample count `n`, sum `S`, and squared
sum `Q`, the equivalent running-moment expression is:

```text
K = sqrt(max(n*Q - S*S, 0)) / (S + 1e-8*n)
```

Defaults match the existing 12-bit experiment:

| Rule | Default |
|---|---|
| Input storage | C-contiguous `uint16`; useful values strictly between 0 and 4095 |
| Window | 7 × 7 native pixels |
| Minimum valid samples | 40 / 49 |
| Minimum valid local mean | greater than 150 DN |
| Centre pixel | must also be valid |
| Excluded border | four native pixels |
| Output aggregation | mean of formed K in 4 × 4 native cells |
| Cell coverage | at least 13 / 16 valid K values |
| Missing output | `NaN`; displayed as black |

These are experiment settings, not universal sensor calibration. The native
kernel supports a configurable saturation limit up to 4095; 16-bit useful-range
data require a different accumulation-range design. Factors 1, 2 and 4 retain
all native K centres while changing the final area aggregation.

Horizontal seven-pixel sums feed a seven-row ring of vertical sums. Integer
moments are exact within the configured 12-bit range; the final expression uses
double precision and exports float32. Workers process separate horizontal bands
with the required halo. Working moment storage scales with image width and
worker count rather than the number of frame pixels.

### Causal preview and signal preservation

AS3 uses the current and previous two **formed K maps**. It needs no future
frame. The first two outputs, or pixels with incomplete history, use current K.
Current invalid pixels stay invalid. A timestamp gap or a QC warning resets the
history. At 25 fps the history spans about 80 ms.

In a deterministic step test, the median delayed a sustained change by **one
frame / 40 ms**. A one-frame event was suppressed. This is a real trade-off,
not an implementation bug. Use `preview='instant'` when temporal fidelity is
more important than visual stability, and retain `k_current`/`bfi_current` for
analysis rather than treating the preview as an unmodified measurement.

### What the colours mean

The displayed proxy is `1 / (K² + 1e-8)`, with a fixed linear JET scale from
0 to 2000 arbitrary units. Blue is a smaller index; red is a larger index.
Higher values saturate in colour only; numerical arrays are not clipped.

This conventional approximation depends on acquisition and scattering
assumptions; it is **not calibrated velocity, volumetric flow, or a percentage
change from baseline**. See [the LSCI model analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC8221943/).
The implementation converts an aggregate K map to an index: this is not the
same operation as averaging native pixelwise indices. Exposure and optical
settings are not inferred from frame rate. A shared numerical colour scale
does not validate physiological comparisons between recordings.

## Python API

```python
from lsci_realtime import Config, Pipeline

processor = Pipeline((2048, 2048), Config(fps=25, threads=2, preview="as3"))

# raw: a native C-contiguous uint16 frame provided by your acquisition code.
# timestamp: a monotonically increasing timestamp in seconds.
result = processor.process(raw, timestamp=timestamp, frame_id=hardware_frame_id)

current_k = result.k_current       # owned float32 map, without temporal smoothing
current_index = result.bfi_current
preview_rgb = result.rgb           # RGB uint8, fixed colour scale
warnings = result.quality.flags
```

`Pipeline` is a single-consumer object. Public outputs own their arrays.
`SpatialContrast(...)(raw, copy=False)` offers a reused buffer for controlled
single-consumer use. See [the small adapter example](examples/camera_adapter.py).

## Motion, illumination and bounded latency

The prototype estimates global motion from low-frequency anatomy thumbnails
with phase correlation and brightness changes from thumbnail means. It records
these as **image-derived proxies** and resets preview history when they exceed
provisional thresholds: 4 native pixels/frame, phase response below 0.5, or a
brightness change above 5%. Frame-ID and timestamp gaps are also recorded.

These flags are not validated clinical rejection criteria. Resetting history
prevents stale-frame mixing; it does not remove motion blur, deformation,
illumination effects, static scattering or noise bias from the current K map.
Low-texture images can also make motion estimation unreliable. The opt-in
[ROI research module](docs/MOTION_MEMORY_2026-12-24.md) evaluates geometric
coordinate compensation separately. Physical artifact compensation remains
a planned, separately validated stage.

`LatestFrameSlot` owns at most one waiting frame and counts overwritten inputs.
This bounds the application's backlog, while SDK queues still require their
own configuration. A production adapter must preserve hardware frame IDs,
record actual exposure/gain, report dropped frames, and synchronize clocks.
Disk writing and the GUI should use independent bounded workers. Old queued
frames must not accumulate silently behind a responsive display.

`RealtimeRunner` measures host receipt before buffer copying, skips an already
stale waiting frame, and marks a late numerical result `displayable=False`.
It retains that result for analysis and counts stale, late and overwritten
frames. The GUI must honour the flag; this does not prevent OS scheduling
stalls or guarantee 25 accepted frames/s. Camera/SDK and actual presentation
remain outside this time boundary. See the adapter example.

Native workers now persist for the lifetime of `SpatialContrast`/`Pipeline`;
use `close()` or a context manager at shutdown. `native_backend='spawn'` remains
available for comparison. Numerical K and exact RGB parity are tested.

## Experimental change-aware preview

```python
processor = Pipeline((2048, 2048), Config(preview="adaptive"))
```

This mode uses robust temporal residuals in log-K and a 3 × 3 spatial-support
gate. `processor.filter.diagnostics()` exposes owned residual-scale and change
maps; these are not calibrated uncertainty/confidence maps. Current analytical
K remains separate. Controlled tests preserve strong supported one-frame
changes, but weak/isolated changes can still be suppressed. The real replay did
not improve ROI CV over AS3, so AS3 remains the default. Physiological accuracy
and scientific novelty are not established by these tests.

## Measured performance

The initial experiment on **2026-12-08** used real historical 2048 × 2048 uint16
frames: 20 warmup frames followed by 120 measured frames per configuration.
The selected two-thread running-moment implementation measured:

| Measurement | Time |
|---|---:|
| Median compute | 15.03 ms |
| P95 compute | 16.24 ms |
| P99 compute | 16.99 ms |
| P95 TIFF-read-to-RGB | 19.78 ms |
| Frames above the 40 ms compute budget | 0 / 120 |

Compute included spatial K, thumbnail QC, causal AS3, a preview index and colour
mapping. It excluded the camera SDK, exposure, GUI/display, input-slot copy and
recording. This repository packages that prototype and additionally returns
the unsmoothed index; the historical numbers are **recorded experiment evidence,
not a guaranteed benchmark for every package version or computer**.

[Recorded timing summary](benchmarks/recorded/2026-12-08-summary.csv) and
[environment](benchmarks/recorded/2026-12-08-environment.json) are included.
The 120-frame experiment is short and does not establish long-run stability.

A fresh replay of the **packaged 0.1.0 code on 2026-12-16** used 120 measured
historical frames after 20 warmup frames, with two native workers. It measured
19.71 ms median, **29.54 ms P95**, 42.44 ms P99 compute and 33.58 ms P95
TIFF-read-to-RGB. **Two of 120 frames exceeded 40 ms.** This newer path also
returns the current index and owned output arrays. The measurements show
variability and do not establish hard real-time guarantees. See the
[package replay summary](benchmarks/recorded/2026-12-16-package-replay.json).

Run your own benchmark:

```bash
# Synthetic native-size input: compute test, not physiological validation.
python -m lsci_realtime benchmark --frames 120 --warmup 20 --threads 2

# Your local TIFF stays outside version control.
python -m lsci_realtime benchmark --tiff /path/to/local.tiff --start 0 \
  --frames 120 --warmup 20 --output outputs/local-benchmark
```

Both commands produce per-frame CSV and a JSON summary. Do not equate playback
fps with measured throughput or compute timing with camera-to-screen latency.

## Descriptive checks on the new recordings

All 488 cached spatial K7 maps from three newer recordings were replayed
causally. In the first two recordings, six fixed vessel/tissue ROI candidates
gave the following descriptive changes with causal AS3:

| Recording | Change in median ROI CV | Retained median vessel/tissue contrast |
|---|---:|---:|
| Reference, 123545 | −5.8% | 99.1% |
| Low signal, 123952 | −8.7% | 99.7% |

These ROI candidates are not independent vessel ground truth; lower CV alone
does not establish useful physiological information. New native RAW recordings
were unavailable during that benchmark. The native timing test used the
historical TIFF, while this quality check used the newer cached K maps.

## Validation and next steps

Tests cover direct-window numerical equivalence, near-constant low-contrast
precision, bad/saturated pixels, coverage, band boundaries, 1/2/4 workers,
causality, gap resets, output ownership, bounded queues and the AS3 impulse
trade-off. CI is configured for Linux and macOS; performance is not asserted
on shared CI runners.

Next milestones:

1. Integrate the actual camera SDK and record exposure, gain and hardware IDs.
2. Measure long-run SDK-to-map and SDK-to-display latency and all frame losses.
3. Validate artifact warnings and correction on controlled motion/light data.
4. Evaluate temporal fidelity and physiological usefulness against independent references.
5. Add vessel segmentation/network analysis as a separate slower worker, with
   explicit handling of stale overlays after motion.

## Repository contents and data policy

Only code, small benchmark summaries, processed stills and **one two-second
preview in MP4/GIF form** are tracked. There are no RAW TIFF stacks, HDF5 banks,
full recordings, patient-level metadata, compiled libraries or model weights.
See [DATA_POLICY.md](DATA_POLICY.md) and [asset provenance](docs/media/provenance.json).
The gallery preserves the processed map pixels and adds English labels/scales;
no generative reconstruction was used.

```text
src/lsci_realtime/       Python API and packaged C++ source
tests/                  Numerical and streaming checks
examples/               Acquisition adapter sketch
benchmarks/recorded/     Small recorded timing tables
docs/media/             English gallery and short preview only
tools/                  Media exporter and repository-content guard
```

## References and license

- [Choosing a model for laser speckle contrast imaging](https://pmc.ncbi.nlm.nih.gov/articles/PMC8221943/):
  assumptions and limitations of the contrast-to-flow relation.
- [Dual-display laparoscopic laser speckle contrast imaging for real-time surgical assistance](https://pmc.ncbi.nlm.nih.gov/articles/PMC6491015/):
  spatial K7, temporal blending and a real-time imaging architecture.

Code is provided under the [MIT license](LICENSE). Demonstration images/video
are excluded from the software license; see [media terms](docs/media/README.md).
This is research software and does not establish clinical diagnostic validity.
