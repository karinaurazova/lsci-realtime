# Changelog

## Unreleased — 0.2.0a1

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
