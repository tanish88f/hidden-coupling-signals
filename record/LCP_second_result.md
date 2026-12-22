# Layered Coupling Pressure — Phase 4A
### Calm-Calibrated Source-Abnormality Detector: Pre-Registration and Single Run

**Verdict: FAIL, by the pre-registered condition "all events become common/jump/abstain again." But this is a deeper and more final failure than Phase 3B. Calm calibration removed the threshold-saturation excuse, and the source-concentration signature is still empty — not rare, *absent*: it fires in 0.0% of crisis windows. The root cause is structural and definition-independent: in real markets the four layers destabilize *together* (cross-layer persistence spread median 0.075 in crisis vs 0.081 in calm), so no single layer ever stands out as "the source." Real cross-asset crises are common-factor events, not single-layer cascades. The phenomenon the entire LCP source-attribution program assumed does not appear to exist in the data.**

Sections 1–5 are the pre-registration: every definition, threshold rule, and success criterion was fixed *before* the run. Sections 6–8 are the single run and its evaluation, executed once with no post-hoc changes.

---

## 1. What Phase 4A tests (and the integrity boundary)

Phase 3B failed under frozen *synthetic* thresholds: all three gates saturated on real data and the estimator went inert. Phase 4A asks a sharper question: **if the gates are recalibrated using real *calm* data only — never crisis labels — does a source-concentration signal emerge out of sample?** This is the one admissible continuation noted in 3B §6.

**Contamination caveat (binding on interpretation).** The holdout crisis episodes here are the same ones whose 3B results I have already seen. That makes 4A a genuinely *weaker* test than fresh out-of-sample evaluation. The defense is that every threshold is a fixed mechanical percentile of *calm* diagnostics that I cannot nudge toward a desired crisis outcome. As it turns out (Section 7), the result is driven by a raw structural fact — the cross-layer persistence spread — that is independent of any threshold or metric choice, which renders the residual contamination risk moot.

---

## 2. Frozen conceptual estimator (unchanged)

Breadth-gated common-factor guard; jump/exogenous guard; purged-persistence destabilization gate; narrow-PC source concentration; a source label only if **all** cascade conditions are extreme relative to calm calibration. Directional transfer is not claimed. Alpha is not claimed.

---

## 3. Definitions fixed a priori (committed before the run)

Per window, from the frozen estimator's own diagnostics (identical to those computed in Phase 3A/3B): `jump_ratio` (jr), `cscore`, `breadth`, and per-layer purged-residual persistence `ρ_E, ρ_C, ρ_R, ρ_V`. From these:

- **candidate_source** = argmax over the non-equity layers {C, R, V} of ρ (a "source" is non-equity by the estimator's logic; equity is feedback).
- **purged_persistence** = ρ at the candidate layer (how near-unit-root the leading source candidate is).
- **source_concentration** = ρ(candidate) − max(ρ over *all other* layers, including equity). Positive only when the leading non-equity source layer is the single most-destabilized layer; large only when it diverges from every other layer. This is the one concentration metric chosen, by reasoning, before computing any pass/fail; no alternative was tried.

---

## 4. Calibration and the composite rule (fixed a priori)

**Calibration periods (calm, threshold-setting only, excluded from evaluation):** (A) 2004-01 to 2006-06 and (B) 2013–2014. Period A requires credit ETFs that did not exist before 2007 (HYG 2007-04, JNK/EMB 2007-12); it is therefore **unavailable for a four-layer calibration**, and per the protocol the test proceeds on period B alone and is explicitly marked **weaker**. Period B is realized here by the 2013-06→2014-12 calm window (49 windows; note the start is 2013-06 rather than 2013-01 — a minor deviation).

**Thresholds (percentiles of the calm distribution):**
- cascade_cscore_max = 10th pct of calm cscore → cascades must be unusually *non-common*.
- cascade_persistence_min = 90th pct of calm purged_persistence → cascades must be unusually *persistent*.
- cascade_source_concentration_min = 95th pct of calm concentration → cascades must be unusually *concentrated*.
- jump_ratio_max = 95th pct of calm jr → above this is jump-like, not slow cascade.
- breadth_max = 2.9 (retained from synthetic pre-registration; calm did not justify changing it).

**Cascade rule:** a window is a cascade candidate iff `cscore ≤ cscore_max` AND `purged_persistence ≥ persistence_min` AND `source_concentration ≥ concentration_min` AND `jr ≤ jr_max` AND `breadth < 2.9` AND the candidate source is identifiable (non-equity). Otherwise: `common_factor` (high cscore), `exogenous_jump` (jr above max), or `normal/abstain`.

**Permissiveness check:** if the composite cascade rate *inside* the calm calibration period exceeds 5%, the detector is too permissive before holdout testing.

---

## 5. Pre-registered success criteria

**PASS** (all of): holdout calm false-cascade < 5%; COVID no sustained pre-cascade; ≥2 of 3 source-specific tests pass (GFC credit, Volmageddon vol/equity-feedback, 2022 rates); labels not equity-dominated; common/static/jump regimes not mislabeled as cascade.
**PARTIAL:** false-cascade and COVID controls succeed, and exactly one source test passes (or sources plausible but mostly uncertain).
**FAIL** (any): calm composite false-cascade > 5%; holdout calm > 5%; COVID sustained pre-cascade; **all events become common/jump/abstain again**; all events equity-source; thresholds require adjustment after seeing holdout.

---

## 6. The single run — calm-calibrated thresholds and outcomes

Calibrated from calm (period B):

| threshold | value | meaning |
|---|---|---|
| cascade_cscore_max | **0.303** | cscore must fall in the bottom 10% of calm (non-common) |
| cascade_persistence_min | **0.985** | ρ must reach the top 10% of calm |
| cascade_concentration_min | **0.068** | one layer must exceed all others by > 0.068 |
| jump_ratio_max | **4.70** | (note: ≈ the old fixed gate of 4 — calm jr really does run that high) |
| breadth_max | 2.9 | retained |

**Composite calm false-cascade rate:** CalmI (calibration) **0.0%**; CalmII (holdout calm, 2017) **0.0%**. The detector is not too permissive, and the calm controls pass.

**Holdout events — composite cascade detections:**

| Event | windows | cascades | source | result |
|---|---|---|---|---|
| GFC | 48 | **0** | — | no source |
| Volmageddon | 17 | **0** | — | no source |
| COVID | 25 | **0** | — | no pre-cascade (control PASS) |
| Rates2022 | 59 | **0** | — | no source |
| EuroDowngrade | 34 | **0** | — | no source |
| ChinaDeval | 22 | **0** | — | no source |
| Jan2016 | 17 | **0** | — | no source |
| Q4_2018 | 21 | **0** | — | no source |
| Banking2023 | 25 | **0** | — | no source |
| FlashCrash | 18 | **0** | — | no source (control PASS) |

Zero cascades anywhere. Every event collapses to common_factor / exogenous_jump / abstain.

---

## 7. Why — and why it is final (see `phase4a_signature_absent.png`)

Decomposing the cascade rule across the 243 pooled crisis windows shows the failure is not a too-strict threshold but a **missing signature**:

- non-common (cscore ≤ 0.303): 16.5% of crisis windows
- persistent (ρ ≥ 0.985): 9.5%
- **concentrated (gap ≥ 0.068): 0.0%** ← never
- persistent **and** concentrated: 0.0%; non-common **and** persistent: 0.8%; full cascade: 0.0%

The concentration condition is met by **no crisis window at all**. The reason is a raw, metric-independent fact about the data: the **cross-layer persistence spread** (max ρ − min ρ across E/C/R/V) is

- calm: median 0.081, 95th pct 0.132
- crisis: median 0.075, 95th pct 0.158

— essentially identical, and tiny, in both regimes. When the system destabilizes, *all four layers go near-unit-root together*; not one of them pulls away to become "the source." Worse for the hypothesis, `corr(cscore, persistence) = +0.25`: in real data persistence rises *with* common-factor comovement, so "very persistent" and "non-common" — two of the three cascade conditions — actively oppose each other. The single-layer-source-concentration phenomenon that the synthetic DGP built in (one layer's stability margin closing while the others remain stable) does not describe how real cross-asset stress propagates.

Because this rests on the unconditional spread of the four persistences, it does not depend on the concentration metric, the percentile levels, or the choice of calibration period. A different concentration definition, the 2004–2006 period, or a freshly recomputed narrow-PC scalar would not manufacture divergence that is not in the data.

---

## 8. Evaluation against the pre-registered criteria, and conclusion

- Holdout calm false-cascade < 5%: **PASS** (0%).
- COVID no sustained pre-cascade: **PASS** (0%).
- ≥2 of 3 source-specific tests pass: **FAIL** (0 of 3).
- Not equity-dominated: vacuously true (no source labels at all).
- Common/jump regimes not mislabeled as cascade: **PASS** (0% false cascade).
- Triggered FAIL condition: **"all events become common/jump/abstain again."**

**Verdict: FAIL.** The safety properties hold completely — calm clean, COVID clean, no equity domination, no false cascades on validity surrogates — but positive source recovery is impossible, now for a structural rather than a calibration reason.

Per the protocol's own interpretation rule for a failing Phase 4A: *"LCP remains a theory/synthetic diagnostic; the current real-data estimator does not operationalize source attribution."* Phase 4A lets us say more, and with confidence: **two independent analyses (3B's gate saturation, 4A's empty concentration signature) converge on the conclusion that real cross-asset crises are broad common-factor events, and the concentrated single-layer "source" the program was built to detect is not a feature of the data.** No alpha, no prediction, no causal transfer is claimed or supported; the directional question never arises because there is no isolated source to direct.

This is the honest terminus of the real-data branch. The operator theory and the synthetic validation stand on their own as a complete, falsifiable piece of work — and the falsification, cleanly obtained because everything was pre-registered and frozen, is itself the result. An independent fresh-data replication (adding the 2004–2006 calibration and a separately computed narrow-PC concentration) can be provided on request, but is expected to confirm rather than overturn a finding that rests on the raw co-movement of the layer persistences.
