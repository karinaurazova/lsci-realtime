# Changelog

## Unreleased — 0.2.0a1

- Keep visible local templates trackable when only the search window crosses
  an image border; do not silently downgrade them to model-only transport.
- Reject every nonzero invalid bilinear K contributor, including weight1/1024.
- Preserve resize pixel-center coordinates when lifting global Euclidean maps.
- Correct source weak-event attribution: the reported4/15 candidate windows
  were already positive in baseline, so they are not new event detections.
- Add opt-in anatomical ROI tracking, explicit model-only transport flags and
  valid-contributor K sampling; the default pipeline is unchanged.
- Add local sector-supported change detection, short fractional memory and
  EMA calibration on post-tracking residual noise with shared gates.
- Add standalone procedural-anatomy validation, research tests, aggregate
  evidence and negative real small-vessel results from the 2026-12-24 experiment.
- Cache RGB lookup channels and use OpenCV masking with pixel-exact parity.
- Add persistent native workers, reusable workspaces and explicit shutdown.
- Add a host-receipt deadline runner with stale/late/overwrite accounting.
- Add an opt-in change-aware preview with residual-scale/change diagnostics.
- Add matched profiles, contention trials, paced replay and K-domain tests.
- Retain AS3 as the default; current numerical K is unchanged.

## 0.1.0 — 2026-12-16

- Package the dense native 7 × 7 running-moment CPU operator.
- Preserve unsmoothed numerical outputs alongside an optional causal median3 preview.
- Add provisional motion/brightness warnings, gap resets and a bounded input slot.
- Add source builds, a small Python API, CLI benchmarks and numerical/streaming tests.
- Include English processed stills, a two-second preview and recorded timing summaries.

This release is a research compute prototype. Live acquisition, long-run
camera-to-screen validation and validated artifact compensation remain open.
