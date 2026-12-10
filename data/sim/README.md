# Recorded data

All files are our simulation outputs (written by `src/`); none come from BATADAL.

- `baseline_long.csv`: 120 days without attack; AEED training data.
- `a*.csv`, `conceal_*.csv`: 28-day attack runs (see [scenarios.md](../../scenarios.md)). Columns: `DATETIME`, 43 SCADA channels (as in BATADAL), `TRUE_L_*` (true tank levels), `ATT_FLAG` (1 = attack active).
- `detection_results.csv`, `concealment_comparison.csv`, `sourcecap_results.csv`: AEED results per run.
