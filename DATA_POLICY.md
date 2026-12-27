# Data and media policy

This repository contains source code, small aggregate benchmark tables,
processed image illustrations and one two-second preview in two formats.
Research updates may add aggregate plots and procedural synthetic validation
tables. These must be distinguished from actual source-recording results;
source tracking coverage is not vessel ground truth.

Do not commit acquisition stacks, raw frames, HDF5 caches, full recordings,
patient-level metadata, private file paths, compiled libraries or credentials.
Keep acquisition inputs under an ignored `data/` directory or elsewhere outside
the repository. Generated outputs belong under ignored `outputs/` or `results/`.

The only allowed tracked video/animation files are:

- `docs/media/causal-preview-2s.mp4`: 2 seconds, 256 × 256, 25 fps.
- `docs/media/causal-preview-2s.gif`: the same excerpt, 10 fps.

Full-length source recordings cannot be reconstructed from these assets.
Processed pictures remain research illustrations. They are not independent
vessel ground truth, a calibrated velocity field or evidence of tissue viability.
The stress recording includes an unidentified region whose physical meaning
has not been established.

`tools/check_repository.py` checks tracked file types, file sizes, local path
leaks and non-English text. `.gitignore` is a convenience; explicitly inspect
the staged file list before publishing. See `docs/media/provenance.json` for
the aggregation and preview methods.
