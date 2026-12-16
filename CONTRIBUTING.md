# Contributing

Install the development extra and run `python -m pytest -q` before submitting
changes. Native math changes need direct-window numerical tests, coverage/border
checks and multiworker equivalence. Streaming changes need causality, gap,
ownership and short-event tests. Keep camera/display timing distinct from
compute timing, and label synthetic inputs explicitly.

Do not add RAW recordings, large outputs, participant data or local caches.
Inspect `git diff --cached --stat` and run `python tools/check_repository.py`.
Any new media must be a short, documented derivative with known provenance.
Keep source comments, documentation, figure labels and commit messages in English.

For performance reports, include input dimensions, useful sensor range,
compiler/platform, thread counts, warmup, sample count, percentiles and timing
boundaries. A smooth output alone is not evidence that physiological changes
are preserved. Artifact warnings require independent validation before they
are described as corrections.
