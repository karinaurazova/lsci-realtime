# Anatomical motion tracking and matched-noise ROI memory

Recorded experiment: **2026-12-24**. Packaged for review on **2026-12-26**.
This opt-in research module is separate from the default AS3 pipeline.

## Findings

Geometric tracking reduced false local candidates in a controlled image-motion
model, but reliable weak-change recovery in small vessels was **not established
on the recordings**. Fractional memory and EMA were compared after matching
their residual log-variance on independent controlled data. This does not
establish a universal winner, physiological accuracy or scientific novelty.

![Recorded experiment overview](media/motion-memory-2026-12-24.png)

The figure uses aggregate tables only. `fixed` samples unchanged coordinates;
`tracked` uses estimated anatomical positions; `oracle` uses known positions in
the controlled model. Noise matching applies to the **tracked memory comparison**;
fixed-coordinate outputs with the same parameters are not noise matched.

## Numerical order and tracking

1. Compute spatial K on the native RAW grid using the existing native operator.
   Do not register, denoise or resize RAW before computing K.
2. Separately reduce intensity to the K-map grid and form low-pass anatomy,
   used only for position estimation.
3. Track fixed reference templates and move target/surround samples on the
   **already formed K map**. Both memories receive the same samples and gate.
4. Preserve failed tracks/current invalid values as missing. Reset history on
   QC warnings and timestamp gaps. Old positions are not new measurements.

`VesselTracker` estimates local translation with a 41 x 41 template, phase
correlation prediction, subpixel NCC refinement and a backward-search check.
Thresholds: NCC >= 0.90, peak gap >= 0.002, backward error <= 0.75 pixels of the
stored 512 grid. Fixed templates avoid incremental template drift. High
correlation alone does not establish anatomical vessel identity.

`HybridTracker` additionally tries an ECC Euclidean transform of the anatomical
region. Global forward/backward correlation, consistency, rotation and a local
NCC check gate this fallback. Accepted fallback positions are marked
`model_only`; they are not independently verified local vessel tracks.
The research setting uses resolution 256 / 40 iterations; a bounded candidate
uses 128 / 20 with the same acceptance thresholds. Neither is a hard time bound.

Sampling uses target radius 3 pixels (29 samples), annulus radii 5 to 8, and
three corresponding target/surround sectors. Bilinear sampling requires finite
positive contributing K values and >= 80% region coverage. Offsets rotate with
an accepted global transform. Units are stored-map pixels, not camera pixels
or micrometres. Intensity and K must share the same grid coordinates.

## Shared detector and temporal memory

`LocalDetector` compares adjacent blocks of local target/surround log-K contrast
at windows 1, 2 and 3. Initial 25 valid samples fit shrunk empirical covariance;
at least two sectors must support the change and one sector may not dominate.
The current sample is scored before entering calibration. Scores are empirical
statistics, not p-values or calibrated physical uncertainty.

`FractionalMemory` implements nonuniform L1 Caputo relaxation in log-K,
order 0.5, time scale 80 ms, with a moving lower terminal and one second of
stored history. This is a short-memory approximation, not an exact full-history
derivative or a blood-flow model. Order 1 gives backward-Euler EMA. The shared
gate blends towards the current sample and reanchors strong supported events.
Missing current samples remain missing; gaps > 60 ms reset history at 25 fps.

EMA time scales are selected on event-free **post-tracking** sequences to match
fractional residual log-variance, then frozen before validation/events. A shared
detector prevents attributing detector differences to the memory model.

## Recorded controlled validation

The original coordinate experiment used a small anatomical reference crop,
known translations, +/- 8% brightness modulation and independent image grain.
K was a continuous analytical vessel-like field plus spatially correlated
sensor-lattice noise. This models image coordinates, **not optical speckle,
exposure integration or moving scatterers**. It does not reproduce every
pixel-integration/double-interpolation effect. A separate formed-K warp probe
was an interpolation fixture, not an estimate of physiological error.

Calibration: 64 K-noise paths / 8 repeated anatomical histories, 400 frames.
Validation: 48 K paths / 12 new histories, 500 frames. Events: 24 K paths /
12 new histories, 180 frames. Histories cycle across K paths; these are not
64 independent joint motion experiments. Calibration and validation use new
seeds, with fixed iid and AR(1) noise conditions.

| Recorded result | Value |
|---|---:|
| Accepted known-motion validation positions | 100% in this limited model |
| Median / P95 estimated coordinate error | 0.040 / 0.083 pixels |
| False candidates, moving fixed coordinates | 3.75-6.34% |
| False candidates, estimated tracking | 1.35-1.48% |
| Maximum held-out EMA/fractional variance mismatch | 3.84%, all four within 5% |

For a known 3% two-frame event with moving iid 1% noise, median peak retention
was 84.0% for fractional memory and 85.0% for EMA after tracking. Fractional
memory had lower paired response NRMSE in some tested conditions, including
short pulses, but detection used the same gate. Retention above 100% is
overshoot, not an improvement. The event table includes response NRMSE over
a 20-frame tail, gain error, overshoot, and conditional delay among detections.
Overlapping event positions/durations are not independent biological replicates.
No clinical significance test is claimed.

The published portable validator uses **procedural anatomy**, not the private
crop. Its results are separately labelled 2026-12-26; it is not an exact
reproduction of the 2026-12-24 coordinate errors or a new biological result.

## Recorded real-data check

The final source pass reread **488 complete native 2048 x 2048 uint16 frames**
(120 / 68 / 300). Incomplete TIFF tails were excluded. Native K was recomputed
before intensity reduction; sources were read-only and size/mtime checked after
processing. Exposure/gain and independently verified camera timestamps are not
available. Acquisition host metadata do not establish exposure duration.
No source pixels or full signal/trajectory banks are included in this update.

Four fixed ROI candidates per recording were inherited from earlier work.
V2 is a low-confidence small-vessel candidate, not independent ground truth.
Coverage below uses all source frames and the research tracker:

| Recording / V2 | Strict local check | Model-only | Total accepted |
|---|---:|---:|---:|
| 123545 | 0.8% | 8.3% | 9.2% |
| 123952 | 80.9% | 10.3% | 91.2% |
| 130642 | 100% | 0% | 100% |

Fixed/tracked comparisons use the same accepted-frame mask. This is conditional
paired analysis: accepted frames do not replace lost tracks. Two QC policies
were retained: `conservative` keeps motion/brightness/gap warnings; `geometric`
is an explicit ablation removing motion-triggered resets from both arms while
retaining brightness/gaps and losses. It is not validated physical correction.
Source noise equality is unknown; controlled noise matching cannot be assumed
to hold in tissue.

Known 3% changes were added to local measurements **after sampling**, identically
in both arms. These probe sensitivity against the measured background; they do
not independently validate geometric placement of a physiological event.
The audit found that all 4/15 tracked candidate windows in 123545 V1 were
already positive in the unchanged baseline (five positions for each duration
1/2/3). There were **0/15 new candidates attributable to the added event**;
the 4/15 count must not be interpreted as improved weak-event detection.
The other eligible V1 recording and stress-recording V2 also yielded no new
candidates. See [the audit and correction](TRACKING_AUDIT_2026-12-27.md).
In the first two V2 regions,
uninterrupted accepted histories were insufficient for this event test.
Thus **reliable small-vessel improvement remains unconfirmed**.

## Timing and limits

The full source pass included two sampling arms and saved stage times. Median
core time was 30-32 ms, but per-recording P99 reached 35-67 ms. Median TIFF
reading alone was about 65-68 ms. These are different workloads from the
preload test below; stage percentiles cannot be added.

The separate preload test repeated one 32-frame fragment per recording five
times (160 calls per condition). It included native K, anatomy preparation,
tracking, one sampling branch, the local detector and fractional memory.
It excluded file reading, RGB/GUI, camera SDK and exposure.

| Recording | Research P99 | Bounded candidate P99 | Bounded calls > 40 ms |
|---|---:|---:|---:|
| 123545 | 32.19 ms | 30.33 ms | 0/160 |
| 123952 | 31.01 ms | 35.10 ms | 1/160 |
| 130642 | 64.39 ms | 30.78 ms | 0/160 |

The bounded candidate missed one of 480 deadlines (maximum 48.75 ms). ROI
coverage also changed; this is not identical-output acceleration or a guarantee
of 25 accepted frames/s. Its checks covered coordinate consistency, coverage
and latency. **Weak-event/noise validation used the research tracker and must
be rerun before transferring those results to the bounded candidate.**

## Reproduce the portable checks

```bash
python -m pip install '.[dev,research]'
python -m pytest -q
# Quick execution check; too small for quantitative conclusions.
python tools/validate_motion_memory.py --quick --output outputs/motion-smoke
# Full independent procedural-anatomy calibration/validation/event experiment.
python tools/validate_motion_memory.py --output outputs/motion-memory
# Replot the archived aggregates; no recording or flash drive needed.
python tools/plot_motion_memory.py
```

Generated outputs/caches remain ignored. Independent noise validation reports
failures rather than treating calibration as proof of a match. Original source
results require private recordings, ROI definitions and earlier QC annotations,
which are deliberately not distributed. Only aggregate source tables are
published; full clinical reprocessing cannot be reproduced from this repo alone.

See [the API example](../examples/tracked_roi.py) for explicit integration.
The default `Pipeline` does not silently enable this module or discard QC.
No absolute velocity, tissue viability or correction of motion-induced speckle
decorrelation is claimed. Next work is independent annotation of vessel
positions, controlled motion/light/flow acquisition and long streaming trials.
