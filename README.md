# Hidden coupling signals: two ways to see market stress early that did not work

I built two signals to measure market links that ordinary correlation misses. Layered Coupling Pressure (LCP) tries to
name the market where stress starts. The tail-state signal (SESL) asks whether industries with similar recent extremes
are about to become more correlated. Both failed on real data. This project shows why, and corrects two conclusions I
first drew from them.

![Three panels. a: the persistence LCP measures in crises and on shuffled days is nearly the same, between 0.94 and 0.98, far above its limit of 0.75. b: how often LCP finds a planted source, falling from 90% to zero as the other markets become more persistent, with real markets where it is zero; a control with nothing planted shows it naming some source in up to 65% of samples. c: variance explained by the tail-state signal beyond simple statistics, four values near zero, all inside the range of the same signal moved in time.](figures/summary.png)

**a:** LCP gives the same reading in crises and on shuffled days. **b:** it finds a planted source only when the other
markets quickly return to normal. Prices do not. **c:** the tail-state signal explains no more of future correlation than
the same signal moved to the wrong dates.

The paper is [paper/main.pdf](paper/main.pdf). It has not been peer reviewed.

## The idea

- **LCP** follows equities, credit, interest rates and volatility. A market that stops returning to its usual level
  is under pressure. If only one does, stress may be starting there.
- **SESL** describes each of 30 industries by its largest losses, gains and drawdowns of the last 63 days, and joins
  industries with similar extremes in a graph. A tightly connected graph should come before higher correlation.

## What the data show

| | Real data | When nothing is there |
|---|---|---|
| LCP: windows from ten stress episodes in which all four markets look under pressure | 100% | 100% |
| LCP: windows naming a single source | none of 414 | none of 850 |
| SESL: variance explained beyond simple statistics, change in correlation, 2005–2026 | −0.1 points | −1.2 to +0.5 points |
| SESL: the same for next month's correlation | −0.3 points | −1.0 to +1.0 points |

- On real data LCP mostly stops at its checks for jumps (313 of 414 windows) and common shocks (97), before
  persistence is read.
- Its persistence test cannot work on price levels. Its limit means that half of a move is gone in 2.4 days, and prices are close to
  random walks. A planted source is found in 90% of samples when the other markets revert fast and in none when they
  are as persistent as real ones.
- The SESL test can see an effect. It finds a planted signal that explains 5% of the remaining variance in at least 92% of samples.

## Two corrections

- In June 2026 I read LCP's silence as evidence that crises have no single source. It is not. The detector gives the same
  answer on shuffled days.
- In July 2026 I reported that SESL cuts the explained variance from 14.4% to 5.6%. Most of that came from training the two
  models on different years. On the same years the loss is 1.5 points. One part of the signal was also broken.

## Limits

- These tests were designed after the first results were known. They are not registered tests.
- The June plan was saved minutes before the run and not deposited in a public registry. It is in [record/](record/README.md).
- The LCP result is about this detector. Stress may still start in one market.
- A very weak tail-state effect could have been missed.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                      # a few seconds
python plots.py                       # the figure and the paper's tables
```

The market results need data that I cannot redistribute.

```bash
pip install yfinance
python data/fetch_prices.py --out data/prices     # for LCP
python data/fetch_public.py                       # for SESL
python analysis/layer_test.py                     # about three minutes
python analysis/tail_forecast.py                  # about two minutes
python analysis/july_check.py                     # what went wrong in July
```

## Where the numbers come from

| Result | Script | Saved output |
|---|---|---|
| LCP on real, shuffled and simulated markets | `analysis/layer_test.py` | `results/layer_test.json`, `results/layer_windows.csv` |
| SESL forecasts, moved copies and planted signals | `analysis/tail_forecast.py` | `results/tail_forecast.json`, `results/tail_features.csv` |
| The July comparison, repeated | `analysis/july_check.py` | `results/july_check.json` |
| First runs, June and July 2026 | `record/` | `record/june-2026/`, `record/july-2026/` |

## What's here

```
layers/           the LCP detector, unchanged since June 2026
tail_state.py     the tail-state signal
analysis/         one script per analysis
data/             how to fetch the data
results/          saved output
record/           the June plan and the first results
paper/            the paper and its LaTeX source
tests/            checks of the code and of the saved results
```

This is research on measuring risk. It is not a trading strategy or investment advice.

To cite the paper: Singh, T. (2026). *Layered Pressure and the Body of the Tail: Two Signals of Hidden Market Coupling That Failed*. Preprint.
https://github.com/tanish88f/hidden-coupling-signals

DOIs are reserved for the paper (10.6084/m9.figshare.35469010) and the code (10.6084/m9.figshare.35469013). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper, results and
figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
