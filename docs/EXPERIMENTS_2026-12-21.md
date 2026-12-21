# Latency and experimental preview — 2026-12-21

This candidate lowers routine overhead and tests an adaptive preview hypothesis.
It does not establish hard real-time guarantees, physical artifact correction,
physiological validity or scientific novelty. AS3 remains the default preview.

## Matched timing

Chronological historical 2048 × 2048 uint16 frames were processed to 512 × 512.
Two native workers, 60 warmup frames and 1,200 measured frames were used. The
original version is an isolated checkout of `d18149b`. Python GC remained enabled.
Stage wrappers were present in both versions. Camera exposure/SDK, input-slot
copy, GUI and recording are excluded from compute timing.

Test host: Apple A18 Pro, 8 GiB RAM, macOS 26.5.2 arm64, Python 3.13.9,
NumPy 2.5.1 and OpenCV 4.13.0. OpenCV used two threads. The packaged native
source was built with `-O3 -std=c++17 -pthread`. These are host-specific
measurements, not portable latency limits.

| Ordinary replay | Median | P99 | Maximum | >40 ms |
|---|---:|---:|---:|---:|
| v0.1.0 | 15.39 ms | 17.69 ms | 22.70 ms | 0 / 1,200 |
| Optimized AS3 | 12.52 ms | 14.63 ms | 16.72 ms | 0 / 1,200 |
| Experimental adaptive | 16.91 ms | 19.82 ms | 28.39 ms | 0 / 1,200 |

The two missed deadlines from the 2026-12-16 short test were not reproduced in
today's ordinary baseline. Comparing its old P99 directly with today's P99
would mix uncontrolled conditions. The matched result shows more headroom,
not proof that rare system stalls have disappeared.

![Compute latency and remaining stalls](media/latency-2026-12-21.png)

The largest avoidable display cost was boolean assignment of black RGB pixels
through NumPy. Cached single-channel OpenCV lookup tables and OpenCV masking
produce exactly the old RGB. An isolated mostly-invalid-map test fell from
about 5.5 ms median to 0.8 ms; rendering-stage P99 in the matched pipeline fell
from 7.52 to 1.62 ms. Map/colour parity is tested.

The native context now allocates its seven-row workspaces and workers once.
Scratch state is reset between frames. All native windows, validity and area
aggregation rules remain unchanged. A spawn backend is retained; pooling alone
is not assumed to be faster on every system.

## CPU contention remains a failure mode

Two separate CPU processes competed during another matched 600-frame trial.

| Contention trial | P99 | Maximum | >40 ms |
|---|---:|---:|---:|
| v0.1.0 | 32.02 ms | 127.21 ms | 2 / 600 |
| Optimized AS3, two persistent workers | 30.50 ms | 57.16 ms | 2 / 600 |
| Optimized renderer, spawn backend | 31.33 ms | 40.70 ms | 1 / 600 |
| One persistent worker | 42.00 ms | 150.30 ms | 14 / 600 |

The one-worker setting is rejected for the target configuration. Miss counts
are small and vary between runs. Neither zero misses in a finite ordinary run
nor the P99 value guarantees future deadlines. Scheduling stalls can appear in
whichever measured stage happened to be running.

## Explicit host-age contract

`RealtimeRunner` uses one monotonic host clock from receipt before buffer copy
to RGB completion. It skips already stale input, marks late output as
non-displayable, resets preview history after a miss, retains late numerical
results and counts stale, late and overwritten frames. The GUI must honour
`displayable`. This policy does not accelerate a stalled computation or create
missing measurements; accepted/dropped frame counts must always accompany it.

After file-source metadata setup, a paced replay processed and delivered all
300 frames with zero overwrites/stale/late outputs. P99 host age was 16.35 ms;
maximum 20.28 ms. This is ready-to-display age, not actual screen presentation.
The initial fixture started pacing before TIFF random-access setup and produced
eight overwritten frames during its startup burst. Both counter reports are
retained; setup timing must be distinguished from active streaming.

## Adaptive candidate and its limitations

`preview='adaptive'` uses robust temporal residuals in log-K. A change must
exceed a residual-scale threshold, have at least three same-sign supporting
samples in a 3 × 3 patch, and not be dominated by one pixel. Supported changes
use current K; quiet regions accumulate more slowly. QC/timestamp/frame-ID
warnings reset history. No RAW statistic or current analytical K is altered.
The fixed-memory exponentially decaying state is not a three-frame window.

![Controlled pulses and weak-signal attenuation](media/controlled-transient-2026-12-21.png)

The controlled tests use known K fields, independent multiplicative log-K noise,
eight seeds, a strong 20% one-frame pulse, a weak 3% pulse, a sustained step,
an isolated outlier and a 2 Hz modulation. They are not a physical speckle-camera
simulation or physiological validation.

At log-noise sigma 0.03, median stationary RMSE was 0.001375 for AS3 and 0.000835
for the candidate. A supported strong pulse retained about 8% amplitude with
AS3 and 100% with the candidate; step-response delay was 40 ms and 0 ms.
However, the candidate retained only about 50% of the weak one-frame pulse.
At noise sigma 0.08 weak retention fell to 29%, and 2 Hz amplitude retention
was 86% versus 92% for AS3. Strong-pulse preservation does not imply preservation
of every rapid physiological change.

## Real replay is less favourable

All 488 cached native-derived K7 maps were replayed with identical QC resets.
New native RAW files were unavailable. Six fixed ROI candidates per reference
and low-signal recording are descriptive, not independent vessel ground truth.

| Recording | Instant median ROI CV | AS3 | Adaptive |
|---|---:|---:|---:|
| Reference 123545 | 0.05690 | 0.05359 | 0.05629 |
| Low signal 123952 | 0.03556 | 0.03246 | 0.03555 |

The candidate retains about 99.9% of instantaneous median vessel/tissue contrast
but does not improve stability over AS3. It passes many coherent changes; those
could be useful events or acquisition artifacts. In 130642 the provisional QC
rule reset history on 172 / 300 frames.

Independent toy noise misses correlated/overlapping K windows, deformation,
illumination and physiological variation. A next research step is transporting
the accumulated state with anatomical motion after native K, using a noise and
covariance model measured independently at fixed exposure/gain. Controlled
flow/motion/light experiments and held-out recordings are needed before this
candidate can become a quantitative/default mode.

## Reproduction

Install `.[dev,tiff,research]`; acquisition inputs remain local.

```bash
python tools/profile_latency.py --tiff /path/to/local.tiff --frames 1200 \
  --warmup 60 --backend pooled --output results/profile
python tools/profile_latency.py --tiff /path/to/local.tiff --frames 600 \
  --load-workers 2 --backend pooled --output results/contention
python tools/replay_deadlines.py --tiff /path/to/local.tiff --output results/paced.json
python tools/evaluate_preview.py --output results/controlled
# With the original local derived-map/QC banks available:
python tools/evaluate_preview.py --bank /path/to/local/maps --qc /path/to/local/qc \
  --output results/preview
```

The baseline comparison uses `git worktree add --detach /tmp/lsci-baseline d18149b`
and `PYTHONPATH=/tmp/lsci-baseline/src` with the same profiling script, without
the backend option (absent from v0.1.0). Run cases sequentially, not in parallel.
[Small summaries](../benchmarks/recorded/2026-12-21/) are tracked; full inputs and
per-frame timing CSVs remain in ignored `results/`. Two static figures were
added; no additional clinical video or RAW frame was uploaded.
