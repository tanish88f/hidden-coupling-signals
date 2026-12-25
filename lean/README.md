# Lean proofs

Lean 4 with Mathlib (v4.37.1). Every file is checked without `sorry` and without new axioms.

**What these files do not prove.** The equality case of Theorem 1; Corollary 1 (random walks, which needs a functional
limit theorem); that `sum w_j w_{j+1} / sum w_j^2` is the lag-one autocorrelation of a moving average; Theorem 2 for
continuous values (the files treat a finite set of values); and nothing about the data, the detector or the forecasts.

| Lean theorem | Statement in the paper | Differences |
|---|---|---|
| `correlation_floor` | Theorem 1: `sqrt(1 - q^2) <= cos(u, u + e)` when `\|e\| <= q \|u\|` and `q < 1` | vectors in any real inner product space; `u + e` is the paper's `v` |
| `above_three_quarters` | Theorem 1: `r > 3/4` when `q^2 < 7/16` | |
| `deviation_eq` | Corollary 2: the deviation from the trailing `M`-day mean is the moving average with weights `(M-1-j)/M` | any series, `M = n + 1` |
| `sum_weights_sq`, `sum_weights_lag`, `lag_one_of_weights` | Corollary 2: the two sums and their ratio `(2M-4)/(2M-1)` | |
| `lag_one_above_three_quarters` | Corollary 2: above `3/4` for `M >= 7` | |
| `total_success_le`, `positive_part_eq_half` | Theorem 2(a) | finite set of values; total variation written as the sum of positive parts, which is half the L1 distance |
| `total_success_le_one` | Theorem 2(a), same law for every source | |
| `impartial_le` | Theorem 2(b) | finite set of values with any action of the permutations of the markets |

Build with `lake exe cache get` and `lake build`; `lake env lean Axioms.lean` prints the axioms
(`propext`, `Classical.choice`, `Quot.sound` only).
