# Demonstration assets

`motion-memory-2026-12-24.png` is an aggregate-only research chart, not a
perfusion map or an anatomical image. It is generated from the archived
2026-12-24 CSV tables by `tools/plot_motion_memory.py`. It includes controlled
model results, real tracking coverage and preloaded processing times; read
[the report](../MOTION_MEMORY_2026-12-24.md) for conditional samples, negative
small-vessel results and deadline misses. No source pixels were used in this
chart, and no new recording excerpts were added with this experiment.

The three maps use the same fixed numerical colour scale. Their source is an
offline registered temporal median of 21 previously formed native-derived K7
maps. Colour represents an uncalibrated flow-related index, not measured speed.
No background subtraction or structural vessel enhancement was used for these
rainbow maps. English headings and colour bars were appended without modifying
the map pixels.

The MP4/GIF contains only the 0.4–2.4 second excerpt of a processed reference
recording, reduced to 256 × 256. It shows causal median3 on cached K maps;
native RAW computation was performed earlier. Playback rate does not establish
live camera-to-screen performance. GIF palette quantisation and video encoding
make these previews unsuitable for reading numerical values.

`provenance.json` records numerical limits, source-map hashes and excerpt details.
No original recording is included. `tools/prepare_media.py` can rebuild the
illustrations if the corresponding local processed inputs are available.

## Media terms

The MIT software license does not apply to demonstration images/video. Rights
to those materials remain with their respective owners; no separate grant for
redistribution of these assets is made here. Synthetic data produced by the
demo command are software test inputs and do not contain clinical recordings.
