# The first runs

These are the records of the first tests, kept as they were written.

- `LCP_plan.md`: the plan for LCP. It was saved at 08:25 UTC on 7 June 2026, and the run started at 08:27. It was not
  deposited in a public registry. An earlier version from 08:06 listed fewer price series and had a slightly different
  rule for leaving series out. The detector and its limits are the same in both.
- `LCP_first_result.md` and `LCP_second_result.md`: what the two runs found and how I read it then.
- `june-2026/`: the code and output of the first run. `run_manifest.json` holds checksums of the detector, and the files
  in `layers/` still match them.
- `july-2026/`: the first tail-state signal (`sesl_lite.py`, `hc_lite.csv.gz`), its test (`ladder.py`) and the result.

Two conclusions in these files are wrong, and the paper corrects them.

1. `LCP_second_result.md` says that crises are common events with no single source. The detector says the same about
   shuffled days, so it gives no evidence either way.
2. `ladder_results.csv` shows the signal lowering R² from 0.144 to 0.056. The two models were trained on different years.

The scripts here need files that are not included. Use the ones in `analysis/`.
