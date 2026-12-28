# Tracking audit aggregates

See [the audit](../../../docs/TRACKING_AUDIT_2026-12-27.md) for interpretation.

- `SOURCE_EVENT_ATTRIBUTION_SUMMARY.csv`: baseline, changed, new and lost
  candidate windows; new means changed-positive and baseline-negative.
- `FORCED_OWN_VS_JOINT_AVAILABILITY.csv`: each pipeline's own available history
  and the common-mask history, which must not replace its coverage denominator.
- `HELDOUT_COORDINATE_SUMMARY.csv`: image-coordinate models on three reference
  images; source pixels are excluded. `baseline` is the old bounded tracker,
  `candidate` uses full global context and checked local reseeding,
  `wide_context` also uses a65x65 local template. Neither prototype is enabled
  in the package. `forced_global=True` deliberately rejects all local matches.
- `FINAL_COORDINATE_SUMMARY.csv`: frozen baseline/wider-template comparison
  with new motion/noise seeds on the same three references; automatic mode.
- `SOURCE_COVERAGE_COMPARISON.csv`: numeric local/model acceptance fractions,
  not independently verified vessel positions.
- `WIDE_SOURCE_EVENT_SUMMARY.csv`: strict-local prototype, all scheduled cases
  and available histories; baseline candidates distinguished from new ones.

Coordinate errors use the stored512 grid. Wrong means error>0.75 pixels.
`wrong_accepted_fraction` is conditional on visible accepted observations;
`wrong_per_visible_frame` uses every visible scheduled frame. Occluded accepted
positions are counted separately. These are constructed geometric conditions,
not optical/physiological simulations. A frame is not an independent experiment.
