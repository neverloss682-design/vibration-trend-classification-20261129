# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08` ($20,
winner-take-all).

`main.py` (Python 3.13, standard library only) reads one JSON line per
`.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) with keys
`timestamps` and `values`, and writes `{"label", "onset_time"}` to the
matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Method: everything in log10 space with medians throughout. Low inactive
floor readings are split off by the largest log gap; rules A/B (fewer
than 15 active readings, or active span under 14 days) give
`insufficient_data`; a change-point scan (trailing pre window vs short
post window) finds the earliest persistent change, localised with 3-day
post windows; early/mid/late post levels give `sustained_rise` /
`step_stable` / `spike_recovery`; with no confirmed change, rule C (a
2–5 reading elevated tail under 7 days from its midpoint) gives
`insufficient_data`, else `no_change`.

Verification: 8/8 public examples pass (labels match, onsets within
2.1 days of the reference answers, tolerance 4 days); cold run of all
8 cases takes ~0.05 s total, far under the 1.2 s per-case cap; two
runs produce byte-identical output.
