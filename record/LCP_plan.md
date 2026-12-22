# Layered Coupling Pressure
### A Cross-Market Operator Theory of Systemic Fragility — Phase 3A: Pre-Registered Real-Data Protocol

**Status:** This document is the *pre-registration*. It is written and frozen **before** the frozen estimator is run on any historical crisis window. Everything below — proxies, transforms, windows, thresholds, episode dates, source hypotheses, controls, baselines, and the go/no-go rules — is committed in advance. The estimator is **not** modified and **no threshold is tuned** in this phase. If the frozen estimator produces incoherent results on real data, that is recorded as a result (PARTIAL/FAIL), not repaired.

---

## 0. What this phase tests, and what it does not

Phase 3A tests one claim and one behavior:
- **Claim:** the frozen breadth-gated CFP-LAR estimator can identify **source-layer concentration** (which of E/C/R/V destabilized) during historical stress episodes, in a way that matches external economic priors better than chance.
- **Behavior:** the estimator **abstains** (or labels common-factor) on ambiguous, coincident-shock, and calm regimes rather than forcing a source.

It does **not** test, and the protocol forbids claiming: directional/causal transfer between layers (Phase 2 showed this is finite-sample unrecoverable), predictive alpha, tradeable signals, or universal crisis prediction. The directional asymmetry remains oracle-only. Source attribution here means *concentration* — which layer’s residual mode went persistent — never *who caused whom*.

---

## 1. The frozen estimator (spec — unchanged from Phase 2C)

Applied to a window of a standardized layer panel $Z\in\mathbb R^{W\times n}$ with a layer index partitioning the $n$ columns into E/C/R/V:

1. **Local jump gate.** window jump ratio $\mathrm{jr}=\max_t\lVert\Delta Z_t\rVert/\mathrm{median}_t\lVert\Delta Z_t\rVert$; if $\mathrm{jr}>4\Rightarrow$ `exogenous_jump`.
2. **Breadth-gated common-factor purge.** PCA on the (per-column z-scored) window; remove principal components whose **layer participation ratio** (breadth) exceeds $\tau=2.9$. Residual $U$.
3. **Common-innovation guard (cscore).** mean pairwise **prewhitened-innovation** correlation across the four layer residual factors; if $\mathrm{cscore}>0.16\Rightarrow$ `common_factor`.
4. **Destabilization / source.** per-layer purged top-factor AR(1) persistence $\rho_k$; hot layers $=\{k:\rho_k>0.75\}$. Among non-equity hot layers: $\ge 2$ independent $\Rightarrow$ `multi_source`; exactly $1\Rightarrow$ single-source cascade (`credit/vol/rates → equity`); a purged broad factor with quiet residual $\Rightarrow$ `common_factor`; equity-only $\Rightarrow$ `equity_feedback`; covariance shock only ($\mathrm{pca\_jump}>0.08$) $\Rightarrow$ `static_correlation`; else `abstain`.
5. **Bootstrap uncertainty layer.** steps 1–4 are run over $n_{\text{boot}}=12$ window perturbations (contiguous sub-windows + small additive noise); a confident label requires a stable modal vote ($\ge 0.5$); a split across two source layers $\Rightarrow$ `multi_source`; instability $\Rightarrow$ `abstain`.

**Frozen constants (do not change):** $W=200$ (primary), $\tau=2.9$, $\rho^\star=0.75$, $\mathrm{cscore}^\star=0.16$, jump $=4$, $\mathrm{pca\_jump}^\star=0.08$, $n_{\text{boot}}=12$, confidence floor $0.5$. Random seed for the bootstrap is fixed per window to the window’s end-date ordinal (reproducible).

**Outputs per window:** modal label, source layer, abstention flag, bootstrap source-layer vote distribution (→ per-layer source probability), cscore, leading-PC breadth, per-layer purged persistence $\rho_k$, source confidence (modal vote share), and the timing relative to the episode’s reference date.

---

## 2. The state transform (the central modeling decision — pre-registered)

The estimator was frozen on a synthetic **level** process $Z_{t+1}=Z_t+B_tZ_t+\varepsilon_t$ whose stable baseline persistence is $\approx 0.5$ and whose cascade source mode runs to $\approx 0.95$. Real series do not natively sit in that regime: returns have AR(1)$\approx 0$ (gate never fires); raw levels/VIX/spreads have AR(1)$\approx 0.95$ (gate always fires). The transform below is chosen **a priori** so that the *factor-purged residual* of the panel has calm-period persistence below the $0.75$ gate and crisis persistence above it — and that property is **verified on a calm baseline before any crisis window is scored** (Section 6, the real-data null). The transform is a fixed modeling choice; it is **not** a tunable threshold.

**Primary representation A — standardized log-levels, factor-purged.** Each series is mapped to a persistent “level”:
- price/ETF series → $\log(\text{adj close})$;
- yields, spreads, VIX/VVIX/MOVE → the level itself (these are already mean-reverting stress states);
each column is z-scored on a **trailing 252-day** window (no look-ahead beyond the window end). The broad common trend is removed by the estimator’s own breadth purge (step 2). Rationale: this is the most direct port of the synthetic generator — $Z$ is an integrated level panel, the common factor is broad (the market trend), and a destabilizing layer is one whose **residual** (relative-value) mode goes from mean-reverting (calm) to near-unit-root (crisis). Cross-asset relative-value spreads are exactly the mean-reverting-in-calm / runaway-in-crisis objects this requires.

**Robustness representation B — standardized realized-vol stress states, factor-purged** (pre-registered arm, Section 8): price series → $k$-day realized volatility ($k=10$); spreads/VIX kept as levels; z-scored identically. Rationale: a second, economically distinct definition of “layer stress.”

Both representations feed the **identical frozen estimator**. Disagreement between A and B is reported, not reconciled by choosing the nicer one.

---

## 3. Data dictionary (yfinance-only core)

All series are daily, adjusted close, from Yahoo Finance. **Funding (F), liquidity (L), and most FX-basis proxies are not available on yfinance** (TED is discontinued; SOFR/OIS, repo, cross-currency basis, Amihud require FRED/microstructure data); they are **excluded** from the core run and their absence is a pre-registered limitation that directly bears on the GFC hypothesis (funding layer unobservable → GFC tests credit only). FRED augmentation is described in Section 10 as an optional extension that does **not** alter the frozen estimator.

| Layer | Tickers (yfinance) | Transform (rep. A) | Notes / availability |
|---|---|---|---|
| **E equities (13)** | SPY, QQQ, IWM, DIA, XLF, XLK, XLE, XLY, XLP, XLV, XLI, XLU, XLB | log-level | broad + all GICS sectors; most from 1998–2000. Wide breadth → cleaner common-factor estimate |
| **C credit (4 + 3 spreads)** | HYG, LQD, JNK, EMB; spreads `log(LQD/HYG)`, `log(LQD/JNK)`, `log(LQD/EMB)` | log-level / log-ratio level | HYG 2007-04, JNK 2007-12, EMB 2007-12, LQD 2002. HY/IG/EM dimensions |
| **R rates (5 ETF + 4 yields + 2 slopes)** | SHY, IEI, IEF, TLT, TIP; ^IRX(13w), ^FVX(5Y), ^TNX(10Y), ^TYX(30Y); slopes `TNX−IRX`, `TYX−FVX` | log-level (ETF), level (yields/slopes) | ETFs 2002–03, TIP 2003, yields long history |
| **V volatility (4)** | ^VIX, ^VXN, ^VVIX, ^MOVE | level | VIX 1990, VXN 2001, VVIX 2007; ^MOVE frequently returns empty on yfinance and is then dropped by admission |
| **FX (optional, off)** | UUP, DX-Y.NYB | log-level | UUP 2007-02; FX **cannot** be a source layer under the frozen estimator |

**Series admission (implemented per episode).** For each episode the panel is built only from series with $\ge W+\mathrm{ZWIN}=452$ valid observations inside the buffered slice $[\text{start}-3\text{y},\ \text{end}]$; dead columns (e.g. an empty `^MOVE`) and series too young for the era (e.g. JNK/EMB for the 2007–08 GFC window) are dropped and logged in `run_manifest.json`. This per-era construction means each episode uses the maximal set of then-existing proxies, and a single empty column cannot poison the panel. A layer must retain $\ge 1$ admitted series and **all four of E/C/R/V must be present** (the frozen estimator requires it); if a layer is unobservable for an era the episode is skipped and recorded in the failure ledger rather than crashing. (The earlier "$\ge 2$ per layer" target is relaxed to $\ge 1$ to accommodate yfinance vol-index availability; thin layers are flagged in the manifest.) Missing values are forward-filled up to 3 trading days, then any remaining incomplete day is excluded window-wide. **Consequence for GFC:** with a 252-day trailing standardization and credit ETFs only existing from 2007-04, GFC is scored from ~2008 onward on HYG/LQD; the 2007 subprime run-up and the funding layer are both unobservable in yfinance, so GFC is PARTIAL by design.

---

## 4. Episodes and pre-registered source hypotheses

Each episode is scored over a window range with a $\ge(W+252)$-day trailing buffer for rolling windows and standardization. Rolling step = 1 trading day; window length $W=200$.

| # | Episode | Scoring range | Reference date | Pre-registered source hypothesis | Type |
|---|---|---|---|---|---|
| 1 | GFC | 2007-06-01 → 2009-06-30 | 2008-09-15 (Lehman) | credit (funding unobservable in yfinance); equity late/insufficient | crisis |
| 2 | Flash Crash | 2010-03-01 → 2010-06-30 | 2010-05-06 | liquidity/microstructure → **invisible at daily freq → abstain** | negative |
| 3 | US downgrade / Eurozone | 2011-05-01 → 2011-12-31 | 2011-08-05 | common/macro/credit; mechanism uncertain | crisis |
| 4 | China devaluation | 2015-06-01 → 2015-10-31 | 2015-08-11 | common/macro; uncertain | crisis |
| 5 | Jan-2016 oil/China | 2015-12-01 → 2016-03-31 | 2016-01-20 | common/credit/macro; uncertain | crisis |
| 6 | Volmageddon | 2017-12-01 → 2018-03-31 | 2018-02-05 | **volatility / equity-feedback** | crisis |
| 7 | Q4-2018 | 2018-09-01 → 2019-01-31 | 2018-12-24 | rates/equity; uncertain | crisis |
| 8 | COVID | 2019-12-01 → 2020-05-31 | 2020-03-23 | **no sustained pre-signal; coincident exogenous** | negative |
| 9 | 2022 rates/inflation | 2021-11-01 → 2022-12-31 | 2022-06-13 | **rates/macro** | crisis |
| 10 | 2023 banking | 2023-01-01 → 2023-06-30 | 2023-03-10 (SVB) | credit/financial-sector (funding unobservable) | crisis |
| C1 | Calm baseline I | 2013-06-01 → 2014-12-31 | — | **abstain / common; NO cascade** (real-data null) | calm |
| C2 | Calm baseline II | 2017-01-01 → 2017-12-31 | — | **abstain / common; NO cascade** (real-data null) | calm |

Hypotheses are scored for match/mismatch **after** the run; they do not influence any setting.

---

## 5. Null-control design (pre-registered)

For each scored window we generate five surrogate panels and run the **identical** frozen estimator. A key point, established on synthetic ground during pipeline validation and committed here: **not every surrogate is a "no-cascade" null for this estimator**, because LCP's cascade signature is precisely "one or more persistent layers in the *absence* of a dominant shared factor." A surrogate that preserves per-layer persistence while destroying the common factor will therefore *manufacture* the multi-source signature — that is expected behavior, not a false positive. The controls are accordingly split into **validity gates** (must be silent) and **characterizations / positive controls** (interpreted, not gated).

**Validity gates (sustained-cascade rate must be $<10\%$):**
1. **Static-correlation surrogate.** i.i.d. multivariate Gaussian with the window's empirical covariance (preserves covariance/PCA, removes *all* autocorrelation). A cascade here would mean LCP is merely reading the covariance. Must be silent.
2. **Block-shuffle.** 20-day block permutation (destroys the monotone persistence build-up; preserves marginals and short-range structure). A cascade here would mean LCP needs no genuine temporal build-up. Must be silent.

A non-silent gate (≥10%) is a transfer **FAIL** — and is **not** repaired by tuning.

**Characterizations / positive controls (reported, not gated):**
3. **Joint phase randomization** (one shared random phase rotation; preserves the full second-order structure — power spectra *and* cross-spectrum — Gaussianizes and destroys nonlinear/higher-order timing). A *non-trivial* cascade rate here is expected and honest: LCP is a second-order detector (PCA + AR(1)), so a linear-Gaussian process with identical autocovariance reproduces a fraction of the calls. This rate **quantifies how much of the source signal is purely second-order** versus dependent on non-Gaussian/nonlinear timing; it is reported as a caveat, never used to pass/fail.
4. **Per-series phase randomization** (independent phase randomization; preserves each series' spectrum, destroys cross-series structure). This is a **positive control for the multi-source detector**: it removes the common factor while keeping per-layer persistence, so it *should* read `multi_source`. Confirming it does validates that the detector keys on independent persistent layers.
5. **Exogenous-jump surrogate** (calm window + one injected $\sim6\sigma$ day). A **positive control for the jump gate**: it should read `exogenous_jump`, not cascade.

The harness records the cascade *rate* and the *modal label* for all five so Phase 3B can read both the gates and the characterizations.

---

## 6. The real-data null (make-or-break, pre-registered)

Before scoring any crisis episode, run the frozen estimator over the two **calm baselines (C1, C2)** in representation A. Required:
- sustained-cascade rate $<10\%$ of calm windows (calm real data should not look like a cascade);
- the per-layer **purged-residual persistence** $\rho_k$ distribution on calm data lies predominantly **below** the $0.75$ gate (confirming the transform places calm real data in the regime the frozen gate expects).

If the calm baseline fails either test, the verdict is at most PARTIAL and the failure ledger records “frozen thresholds mis-calibrated for real data” — **the thresholds are not adjusted.** This is the single most important guardrail in the phase: it detects synthetic-to-real distribution shift honestly.

---

## 7. Evaluation tables (deliverable formats)

- **Event table** (one row per episode × representation): modal source label over the pre-reference run-up window, abstention fraction, mean cscore, mean leading-PC breadth, source confidence, first date the modal source appears, and lead/lag vs the reference date.
- **Negative-control table:** for COVID and Flash Crash, the sustained-pre-cascade fraction in the run-up window (must be low) and the coincident label at the reference date.
- **Source-consistency table:** modal source vs pre-registered hypothesis → {match, partial, mismatch, abstain}; a single accuracy-vs-prior summary (descriptive, not optimized).
- **Abstention table:** abstention fraction per episode, with episodes flagged “ambiguous” a priori (2011, 2015, 2016) expected to abstain more.
- **Baseline-comparison table:** per episode, the dates each baseline (realized vol, average pairwise correlation, PC1 variance share, credit spread `log(LQD/HYG)`, VIX level, equity drawdown) crosses its 90th-percentile, vs LCP’s source-onset date — showing whether LCP adds *attribution* beyond coincident *stress*.
- **Robustness table:** modal source stability across arms (Section 8).
- **Failure ledger:** every episode × arm where LCP abstains, contradicts its prior, or a control fires, with the diagnostic vector (cscore, breadth, $\rho_k$, jr).

---

## 8. Robustness arms (pre-registered grid)

Each crisis episode is re-scored across:
- **Window:** $W\in\{150,200,250\}$ (200 primary).
- **Representation:** A (log-levels) vs B (realized-vol).
- **Purge:** factor-purged (default) vs raw (no breadth purge) — to show the purge’s effect on equity dominance.
- **Proxy set:** credit = HYG-based vs JNK-based; rates = TLT-based vs IEF/yield-based; equity = broad (SPY/QQQ/IWM) vs sector-augmented.
- **Layer set:** E/C/R/V vs E/C/R/V+FX (UUP) where available.

Reported as the fraction of arms agreeing with the primary modal source, per episode. High instability across arms is itself a finding (source under-identified).

---

## 9. Baseline comparison (what LCP must beat to be interesting)

LCP is *not* expected to beat baselines at detecting that stress rose — every baseline does that coincidentally. LCP is interesting only if it **attributes** the stress to a layer **consistently with priors** and **abstains** when attribution is unwarranted, where the baselines (a single scalar going up) cannot attribute at all. The baseline table makes this explicit; no statistical superiority over baselines is claimed for detection timing.

---

## 10. Go / No-Go criteria (committed)

**PASS** (all):
- GFC shows a **credit-layer** source no later than equity (funding unobservable, so credit is the testable proxy);
- Volmageddon shows **volatility / equity-feedback** source;
- COVID shows **no sustained pre-event cascade** (coincident/exogenous at the reference date);
- calm baselines and static/common surrogates produce **<10% false cascade**;
- a-priori ambiguous episodes (2011/2015/2016) **abstain or label uncertain**;
- source labels are **not dominated by equity** due to proxy count/size (checked via raw-vs-purged arm).

**PARTIAL PASS:**
- some episode sources match priors but the **funding layer remains unobservable** (expected, given yfinance);
- strong abstention under ambiguity; **no false cascades** under controls/calm;
- representation A/B agree on the clear episodes (Volmageddon, 2022) but not the ambiguous ones.

**FAIL** (any):
- common factors frequently labeled cascade (calm/common/static surrogates fire);
- COVID or static-correlation regimes produce **sustained false source labels**;
- **all** episodes collapse to equity-source;
- proxy mixing / representation choice destroys source identification entirely;
- the only way to get sensible output is to **tune thresholds after seeing real data** (→ automatic FAIL).

---

## 11. Exact real-data run instructions

1. Environment: `pip install yfinance pandas numpy scipy matplotlib`. Place the frozen estimator files (`lcp_core.py`, `cfp_estimator.py`, `cfp_robust.py`) and `lcp_phase3a.py` in one directory.
2. Smoke test (no network): `python lcp_phase3a.py --mode synthetic_smoke` — fabricates a fake panel with an injected credit→equity episode and a calm stretch; confirms the full pipeline (state build → frozen estimator → controls → baselines → figures → JSON/CSV) runs and that the injected episode is detected and the calm stretch abstains.
3. Real run: `python lcp_phase3a.py --mode download --start 2005-01-01 --end 2024-12-31 --representation A --out results_3A/`. Downloads once, slices per episode, runs the real-data null (C1/C2) **first**, then episodes, controls, baselines, robustness arms, and writes:
   - `event_table.csv`, `source_consistency.csv`, `negative_controls.csv`, `abstention.csv`, `baseline_comparison.csv`, `robustness.csv`, `failure_ledger.csv`;
   - `timeline_<episode>.png` (per-layer source probability + abstention + reference date), `controls_<episode>.png`, `calm_null.png`, `summary_<>.png`;
   - `phase3a_results.json` (everything, machine-readable), `run_manifest.json` (tickers actually downloaded, availability per episode, dropped series, library versions, git-frozen estimator hashes).
4. Return `phase3a_results.json` + the CSVs + the calm-null and timeline PNGs for Phase 3B evaluation. **Do not** change any estimator constant between the smoke test and the real run; the manifest records the hashes to prove the estimator was untouched.

---

*Pre-registration ends here. No real data has been seen. The estimator is frozen; the transform, episodes, hypotheses, controls, baselines, robustness grid, and decision rules are fixed. The real-data null on calm periods is the primary guardrail against synthetic-to-real distribution shift, and a need to tune after seeing data is, by prior commitment, a FAIL. Source attribution means layer concentration, never directional transfer, never alpha, never crisis prediction.*
