# Archived motion / ROI-memory experiment

These are small, unmodified aggregate tables from the local 2026-12-24 run.
See [the full interpretation](../../../docs/MOTION_MEMORY_2026-12-24.md).
No RAW, frame images, complete source signals or trajectory banks are included.

- `POST_TRACKING_CALIBRATION.csv`: event-free controlled threshold/EMA tau
  fitting, before independent validation and before events.
- `CONTROLLED_NULL.csv`: independent constant-K validation; false candidate
  fractions are conditional on ready/finite samples. `output_variance_ratio`
  is EMA / fractional log-variance. The matched comparison is `tracked`.
- `CONTROLLED_EVENT_SUMMARY.csv`: controlled 3% events; `first`, `peak`,
  NRMSE and gain error are medians, `detected` and `overshoot` are fractions.
  Delay is conditional on detection; durations are frames at 25 fps.
- `TRACKING_COVERAGE_SUMMARY.csv`: all-frame source coverage. `valid_fraction`
  includes `model_fraction`; `strict_fraction` excludes model-only transport.
- `SOURCE_EVENT_SUMMARY.csv`: added local measurements after sampling.
  Peak is a mean; detection is a fraction; `cases` counts positions at each
  duration, not independent animals/patients. Only model-assisted quality tier
  was eligible for this probe. Both QC policies are explicitly labelled.
- `SOURCE_SETTINGS.csv`: inherited frozen source settings, not a demonstration
  that real source noise is matched or the false-positive rate is calibrated.
- `PRELOADED_LATENCY_SUMMARY.csv`: 32-frame fragments repeated five times per
  condition; milliseconds. `valid_fraction` is accepted ROI fraction. These
  calls are not independent biological samples. File/RGB/GUI/SDK are excluded.
- `SOURCE_STAGE_SUMMARY.csv`: chronological source pass including both sampling
  arms. Reading is separate from core processing; stage percentiles cannot be
  added. Do not equate this workload with the preloaded benchmark.
- `BOUNDED_QUALITY_SUMMARY.csv`: fast/reference coverage fractions and mean
  positional disagreement in stored-map pixels, conditional on both accepted.
  Disagreement is not real-video ground-truth error.
- `VALIDATION.json`: archived checks (18 tests at experiment time). Publication
  tests are broader; see the separately dated portable validation.

`recording` codes and ROI candidates agree with the previously published
illustrations. No patient-level identifiers or private filesystem paths are
included. The 12 source ROI candidates are not independent vessel ground truth.
The original source experiment cannot be rerun without its private recordings
and earlier QC/ROI definitions. The portable synthetic validator requires none.
