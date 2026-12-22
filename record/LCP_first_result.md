# Layered Coupling Pressure — Phase 3B: Real-Data Evaluation

**Verdict against the pre-registered protocol: FAIL on real-data source recovery. The estimator does not transfer. It fails *safe* — it never hallucinates a source — but it never recovers one either, and restoring function would require re-tuning the frozen thresholds after seeing the data, which the pre-registration committed in advance to treating as a fail.**

This is the fork Phase 1 anticipated, resolved by data. The operator theory and the synthetic validation stand; the frozen estimator, ported unchanged to real markets, does not.

---

## 1. What the estimator actually did

Across all ten crisis episodes, two negative controls, and two calm baselines, the modal source layer was **empty in every single case**. No episode produced a sustained single-layer cascade. The labels collapsed onto two inert outcomes:

| Episode | Type | Modal label | Source | Prior | Consistency |
|---|---|---|---|---|---|
| CalmI | calm | exogenous_jump | — | abstain/common | **mismatch** |
| CalmII | calm | exogenous_jump | — | abstain/common | **mismatch** |
| GFC | crisis | common_factor (pre-Lehman window) | — | credit | **mismatch** |
| FlashCrash | negative | common_factor | — | abstain | partial |
| EuroDowngrade | crisis | common_factor | — | credit/common | match |
| ChinaDeval | crisis | common_factor | — | common/credit | match |
| Jan2016 | crisis | exogenous_jump | — | common/credit | **mismatch** |
| Volmageddon | crisis | exogenous_jump | — | **vol/equity** | **mismatch** |
| Q4_2018 | crisis | exogenous_jump | — | rates/equity/common | **mismatch** |
| COVID | negative | exogenous_jump | — | exogenous | match |
| Rates2022 | crisis | exogenous_jump | — | **rates** | **mismatch** |
| Banking2023 | crisis | common_factor | — | **credit** | **mismatch** |

Three "matches" (Euro, ChinaDeval, COVID) occur only because those priors *already allowed* the inert label (common or exogenous). Every episode with a **specific** source prior — GFC=credit, Volmageddon=vol, Rates2022=rates, Banking2023=credit — is a mismatch. The estimator never once isolated the hypothesized layer.

---

## 2. Why: all three frozen gates saturate on real data

See `phase3b_gate_saturation.png`. The mechanism is unambiguous and is exactly the synthetic-to-real distribution shift the pre-registration was built to detect:

- **Persistence gate ρ\*=0.75 — saturated.** The mean factor-purged residual persistence is **ρ̄ = 0.88–0.96 in every episode, calm and crisis alike** (CalmI 0.92, CalmII 0.95). Real relative-value residuals are persistent at ~0.9 everywhere; they are *not* mean-reverting at ~0.5 in calm as the synthetic baseline assumed. So every layer is "hot" in every window. The destabilization detector cannot discriminate because it is always saturated.
- **Common-factor guard cscore\*=0.16 — saturated.** Mean cscore is **0.34–0.60 everywhere**, calm ≈ crisis (calm ≈ 0.45). Whenever a window is not pre-empted by the jump gate, this guard labels it `common_factor`. It, too, cannot discriminate.
- **Jump gate jr\*=4 — mis-fires.** Mean jump ratio is **3.6–8.2**, and it exceeds 4 on most windows of every episode **including both calm baselines** (CalmI jr̄=4.31, CalmII jr̄=5.53). Fat-tailed real returns across ~30 series routinely produce a max-to-median daily-norm ratio above 4; the synthetic calibration only ever saw thin-tailed idiosyncratic noise plus injected shocks. So `exogenous_jump` becomes the default label.

The three thresholds were each calibrated to a synthetic regime (baseline persistence ~0.5, thin tails, low common cscore). On real data all three sit on the wrong side of their gate at all times. The estimator therefore never reaches the source-isolation branch: it bounces between `exogenous_jump` (jr>4, most windows) and `common_factor` (otherwise), and `modal_source` is `None` for all twelve cases.

This is a genuine calibration mismatch, not an implementation artifact. Standardization is trailing (no look-ahead); the jump ratio on fat-tailed standardized returns *should* exceed 4 routinely; the residual persistence of cointegrated real series *is* ~0.9. The harness reproduced clean behavior on synthetic data and on the offline smoke test; the failure is the estimator meeting the real world, exactly as the protocol was designed to expose.

---

## 3. Mapping to the pre-registered GO / NO-GO

**What passed (the safety / validity properties — these held):**
- **Validity controls clean.** Static-correlation and block-shuffle surrogates produced **0% cascades in every episode**. The estimator does not cascade off covariance structure or off destroyed-persistence data.
- **No false cascades anywhere.** Calm false-cascade rate = 0%; no episode false-cascades. The 2C "abstain rather than invent" property held — arguably too well.
- **COVID / Flash Crash negative controls.** Sustained pre-reference cascade = **0%** for both. (The check-scaffold line mis-reports COVID due to a `0.0 or 1.0` truthiness bug in the scaffold only; the underlying negative-control table is correct at 0%.)
- **No equity dominance.** Equity never dominates the source labels — though only because there are no source labels at all.

**What failed (the positive-recovery properties — the headline test):**
- **GFC credit source:** FAIL (pre-Lehman window reads common_factor; post-Lehman reads exogenous_jump; credit never isolated).
- **Volmageddon vol/equity-feedback:** FAIL (exogenous_jump).
- **Rates2022 rates source:** FAIL (exogenous_jump modal, though see the one flicker in §4).
- **Banking2023 credit source:** FAIL (common_factor).
- **Ambiguous episodes abstain/uncertain:** PARTIAL — Euro and ChinaDeval read common (acceptable), but Jan2016 reads exogenous_jump, not abstain/common.
- **Calm null *in spirit*:** FAIL. The literal pre-registered calm gate ("<10% false cascade") passes at 0%, but the calibration check it was guarding — calm should read abstain/common and calm persistence should sit *below* the 0.75 gate — fails hard: calm reads `exogenous_jump` 100% and calm ρ̄ ≈ 0.92–0.95, far above the gate.

**The decisive fail condition.** The pre-registration listed, verbatim, as an automatic FAIL: *"the only way to get sensible output is to tune thresholds after seeing real data."* To recover any source attribution, **all three** thresholds would need wholesale recalibration (jump well above 4, cscore well above 0.16, ρ near 0.97). That is precisely the post-hoc tuning the protocol pre-committed to refusing. **Verdict: FAIL.**

---

## 4. Two honest caveats that do not change the verdict

- **One genuine flicker.** Rates2022 shows rates- and vol-layer source probability rising to ~0.6–0.77 in **late September–November 2022** (visible in `timeline_Rates2022.png`) — the UK gilt / LDI crisis, a real rates-vol event at roughly the right time. Banking2023 shows a small vol bump at the SVB reference, and EuroDowngrade a brief vol spike at onset. These are transient, sub-modal, not robust across arms, and never become the episode call — but they are not nothing. They hint that in level space with a *real-calibrated* persistence gate there may be residual signal. Under the frozen thresholds, nothing sustains.
- **Robustness arms.** Where the estimator settled on a label it was at least stable to window/representation choices (GFC, Euro, Volmageddon, Rates2022 agreement 0.83–1.00 on `exogenous_jump`; ChinaDeval/Q4/Banking lower) — but stability of an *inert* label is not evidence of recovery.

---

## 5. What this means for the program

This is a clean, disciplined **negative result**, and the discipline is the point. A less careful program would now move the three thresholds until GFC "shows credit" and Volmageddon "shows vol," re-run the same ten episodes, and report a triumphant transfer. That would be textbook overfitting to twelve hand-picked events. The pre-registration forecloses it. We can therefore state plainly, and trust the statement:

1. **The frozen LCP estimator does not transfer to real markets.** Source attribution by spectral concentration, with thresholds fixed on synthetic data, does not survive contact with real residual dynamics (persistence ~0.9 everywhere) and real return tails (jr>4 routinely).
2. **It fails safe, not dangerous.** It does not manufacture false sources, does not collapse to equity, does not false-cascade on calm or on validity surrogates. The conservatism engineered in 2C held; it simply dominated to the point of inertness.
3. **The directional claim remains unmade**, as it must — there was never any source to attribute a direction to.

The honest fork from Phase 1 resolves toward the second branch: **as it stands, LCP is an elegant operator theory and a synthetic-regime instrument, not a working real-data fragility detector.** No alpha, no crisis prediction, no causal transfer is claimed or supported.

---

## 6. What is legitimately available next — as a NEW experiment, not a rescue

The current ten episodes are now **burned for confirmatory purposes** — I have seen their results, so any threshold change validated against them would be in-sample and inadmissible. With that constraint stated honestly, the only defensible continuation is a **new pre-registration**:

- **Calibrate the three gates on calm real data, then test on crises.** Set ρ\*, cscore\*, and jr\* at (say) the 95th percentile of the *calm-period* diagnostic distributions, so calm reads abstain by construction, and ask whether crises exceed them. This is "calibrate on calm, test on crisis" — a legitimate design, but it is a **different estimator** and a **different experiment**, and it must be validated on **genuinely out-of-sample episodes** (post-2024, or a held-out continent/asset class), not on these ten.
- **Reconsider the state in level space with a relative-persistence gate.** The flicker at the 2022 gilt crisis suggests the residual *change* in persistence (crisis ρ minus its own trailing-calm ρ) may carry the signal the absolute gate cannot. That, too, is a new estimator requiring its own pre-registration.
- **Accept the negative result and stop.** Also entirely defensible. The synthetic theory is complete and honest; the real-data transfer is falsified under frozen calibration; that is a publishable, trustworthy finding on its own.

Whichever path: the estimator is no longer frozen-and-validated for real data, the threshold mismatch is documented, and nothing here licenses tuning-to-fit on the episodes already seen.
