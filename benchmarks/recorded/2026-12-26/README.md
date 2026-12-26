# Portable publication validation

This new run uses **procedural anatomy**, not a clinical reference crop. It
checks the packaged research implementation without private recordings or
sibling experiment directories. It does not replace the 2026-12-24 evidence.

Command (after installing the `research` extra):

```bash
python tools/validate_motion_memory.py --output outputs/motion-memory
```

Full counts: 64 calibration / 48 validation / 24 event K paths, with 8 / 12 / 12
repeated anatomical histories respectively. Those repetitions are disclosed in
`SUMMARY.json`. The model is geometric image motion, not optical speckle or
exposure physics. Seeds and procedural reference are defined by the script.

`POST_TRACKING_CALIBRATION.csv` freezes event-free thresholds/EMA scales;
`CONTROLLED_NULL.csv` is independent validation. All four tracked variance
ratios were within 5% (maximum difference 3.77%). This is a controlled noise
comparison, not physiological calibration. The output summary records runtime
versions; small numerical differences across libraries/hosts are possible.

Original test counts: 39 existing pipeline tests + 18 ported experiment tests
+ 15 additional boundary cases = **72 local tests passed**. Full procedural
validation, an isolated wheel installation and CLI/API execution checks were
performed separately. Remote CI results belong to the exact pushed commit.
