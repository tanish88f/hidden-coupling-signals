# Two signals of hidden market coupling that failed, and why

I built two signals to measure market links that ordinary correlation misses. Layered Coupling Pressure (LCP) tries to
name the market where stress starts. The tail-state signal (SESL) asks whether industries with similar recent extremes
are about to become more correlated. Both failed on real data. This project shows why, and corrects two conclusions I
first drew from them.

![Three panels. a: the lag-one correlation of a series lies on or above the curve sqrt(1-q^2), where q compares daily changes with the spread of the series, so random walks, which have small q, are far above the detector's limit of 0.75. b: what a window of 200 days measures for true persistence 0.3, 0.75, 0.97 and a random walk. c: how often a planted source is named, against the persistence of the other markets: the detector falls to zero, a rule naming the most persistent market falls more slowly, and the chance level is one in three.](figures/principle.png)

**The persistence check cannot work on price levels.** LCP calls a market stressed when the lag-one correlation of its
main factor exceeds 0.75. For a series with `q < 1` that correlation is at least `sqrt(1 - q^2)`, where `q` compares
the daily changes of the series with its movement around its mean. For a random walk `q` is small, and prices are close to random walks.

The paper is [paper/main.pdf](paper/main.pdf). It has not been peer reviewed.

## What is proved

| | Result, under the assumptions stated in the paper |
|---|---|
| Theorem 1 | For any series with `q < 1`, the lag-one correlation is at least `sqrt(1 - q^2)`, with equality exactly when the changes are orthogonal to the later values. |
| Corollaries 1 and 2 | A random walk passes any fixed limit below one with probability tending to one; measuring it from its trailing `M`-day mean leaves lag-one autocorrelation `(2M-4)/(2M-1)`. |
| Theorem 2 | If the values a rule reads have the same law whichever of `K` markets is the source, it names the source at most once in `K` on average. |

Theorem 1, the weights and sums behind Corollary 2 and Theorem 2 on a finite set are also proved in Lean 4 with
Mathlib: [lean/](lean/).

## What the data show

| Question | Answer |
|---|---|
| Does LCP name a source in ten stress episodes? | No single source, in any of them. |
| Does its persistence check see anything on real data? | No. All four markets pass it in every window of the ten episodes, and on shuffled days too. |
| Can it find a planted source? | Only when the other markets revert fast: 92% of samples at persistence 0.3, at most 2% from 0.8 up. |
| Does SESL forecast correlation? | It adds nothing detectable in 5,471 daily forecasts, 2005–2026. |
| Could that test have found an effect? | Yes: a planted signal explaining 5% of the remaining variance is detected in at least 92% of samples. |

In June 2026 I read LCP's silence as evidence that crises have no single source. It is not: the detector gives the same
reading on shuffled days. In July 2026 I reported that SESL cuts the explained variance from 14.4% to 5.6%. Most of that
came from training the two models on different years.

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py          # random walks, printed numbers, figures and tables (under a minute)
python reproduce.py --slow   # also the planted-source simulations (a few minutes more)
python -m pytest             # checks of the theorems, the code and the saved results
```

The market analyses need data that cannot be redistributed. With the data present, `reproduce.py` reruns them too:

```bash
pip install yfinance
python data/fetch_prices.py --out data/prices     # for LCP
python data/fetch_public.py                       # for SESL
```

## Files

| Path | Content |
|---|---|
| `paper/` | the paper, its LaTeX source, figures and tables |
| `analysis/` | one script per analysis; results go to `results/` |
| `layers/` | the LCP detector, unchanged since June 2026 |
| `tail_state.py` | the tail-state signal |
| `results/` | saved results; `tail_features.csv` holds the daily tail features, so `analysis/tail_forecast.py` needs only the FRED series |
| `record/` | the June plan and the June and July results, as they were |
| `data/` | how to fetch the data |
| `plots.py`, `figstyle.py` | figures and tables |
| `lean/` | Lean proofs |
| `reproduce.py`, `tests/` | checks |

Limits: the analyses were designed after the first results were known and are not registered tests. The June plan was
saved minutes before the run and not deposited in a public registry ([record/](record/README.md)). A very weak
tail-state effect could have been missed. This is research on measuring risk, not a trading strategy or investment
advice.

Version 2.0 adds Theorems 1 and 2. The planted-source simulations were redone with their own random seeds, so that
they can be rerun without market data; the numbers change by sampling error.

## Cite

Singh, T. (2026). *Layered Pressure and the Body of the Tail: Two Signals of Hidden Market Coupling That Failed*.
Working paper, version 2.0. https://github.com/tanish88f/hidden-coupling-signals (see [CITATION.cff](CITATION.cff)).
DOIs are reserved for the paper (10.6084/m9.figshare.35469010) and the code (10.6084/m9.figshare.35469013); they are
not active yet, so please cite this repository for now.

---

© 2026 Tanish Singh · Iowa State University · Code under the [MIT License](LICENSE). The paper, results and figures
under [CC BY 4.0](paper/LICENSE.md).
