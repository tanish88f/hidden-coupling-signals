#!/usr/bin/env python3
"""
LCP Phase 3A — pre-registered real-data protocol harness.

Runs the FROZEN breadth-gated CFP-LAR estimator (cfp_robust.classify_robust,
cfp_estimator.*, lcp_core.*) — UNCHANGED, NO threshold tuning — over historical
crisis episodes and calm baselines, with null controls, baseline comparisons,
robustness arms, source-consistency scoring, and a failure ledger.

Tests SOURCE-LAYER CONCENTRATION + appropriate ABSTENTION only.
NOT directional transfer. NOT alpha. NOT crisis prediction.

Usage:
  python lcp_phase3a.py --mode synthetic_smoke              # offline pipeline test
  python lcp_phase3a.py --mode download --out results_3A/   # real run (needs internet)

Outputs: event_table.csv, source_consistency.csv, negative_controls.csv,
abstention.csv, baseline_comparison.csv, robustness.csv, failure_ledger.csv,
timeline_<ep>.png, controls_<ep>.png, calm_null.png, phase3a_results.json,
run_manifest.json.
"""
import argparse, json, os, sys, hashlib, warnings, datetime as dt
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# ---- frozen estimator (do not modify) ----
import lcp_core
from lcp_core import LAYERS
import cfp_estimator as CE
import cfp_robust as CR

# ============================================================================
# 1. DATA DICTIONARY  (ticker -> layer, kind)   kind: price | yield | level
# ============================================================================
# kind drives the transform: rep A -> price:log-level, yield/level:level;
#                            rep B -> price:realized-vol, yield/level:level.
DATA_DICT = {
    # Equities (broad + GICS sectors; most from 1998-2000) -> breadth for the common factor
    "SPY": ("E", "price"), "QQQ": ("E", "price"), "IWM": ("E", "price"), "DIA": ("E", "price"),
    "XLF": ("E", "price"), "XLK": ("E", "price"), "XLE": ("E", "price"), "XLY": ("E", "price"),
    "XLP": ("E", "price"), "XLV": ("E", "price"), "XLI": ("E", "price"), "XLU": ("E", "price"),
    "XLB": ("E", "price"),
    # Credit (HY + IG + EM; spreads derived below). HYG 2007-04, JNK 2007-12, EMB 2007-12, LQD 2002
    "HYG": ("C", "price"), "LQD": ("C", "price"), "JNK": ("C", "price"), "EMB": ("C", "price"),
    # Rates (curve via ETFs + yields + slope). ETFs 2002-03, TIP 2003, yields long history
    "SHY": ("R", "price"), "IEI": ("R", "price"), "IEF": ("R", "price"), "TLT": ("R", "price"),
    "TIP": ("R", "price"),
    "^IRX": ("R", "yield"), "^FVX": ("R", "yield"), "^TNX": ("R", "yield"), "^TYX": ("R", "yield"),
    # Volatility (equity + cross-asset vol). VIX 1990, VXN 2001, VVIX 2007, MOVE often unavailable
    "^VIX": ("V", "level"), "^VXN": ("V", "level"), "^VVIX": ("V", "level"), "^MOVE": ("V", "level"),
    # FX (optional, off by default; cannot be a SOURCE layer under the frozen estimator)
    "UUP": ("FX", "price"),
}
# Derived columns (computed after download from whatever survived admission):
def _derive(close):
    d = {}
    if "LQD" in close and "HYG" in close:
        d["CRED_SPR_LQD_HYG"] = ("C", "level", np.log(close["LQD"] / close["HYG"]))
    if "LQD" in close and "JNK" in close:
        d["CRED_SPR_LQD_JNK"] = ("C", "level", np.log(close["LQD"] / close["JNK"]))
    if "LQD" in close and "EMB" in close:
        d["CRED_SPR_LQD_EMB"] = ("C", "level", np.log(close["LQD"] / close["EMB"]))
    if "^TNX" in close and "^IRX" in close:
        d["RATE_SLOPE_10_3M"] = ("R", "level", close["^TNX"] - close["^IRX"])
    if "^TYX" in close and "^FVX" in close:
        d["RATE_SLOPE_30_5"] = ("R", "level", close["^TYX"] - close["^FVX"])
    return d

CORE_TICKERS = [t for t in DATA_DICT if DATA_DICT[t][0] in ("E", "C", "R", "V")]
FX_TICKERS = [t for t in DATA_DICT if DATA_DICT[t][0] == "FX"]

# ============================================================================
# 2. EPISODES + pre-registered source hypotheses
# ============================================================================
EPISODES = {
    "GFC":            dict(start="2007-06-01", end="2009-06-30", ref="2008-09-15", hyp=["C"],      type="crisis"),
    "FlashCrash":     dict(start="2010-03-01", end="2010-06-30", ref="2010-05-06", hyp=["abstain"],type="negative"),
    "EuroDowngrade":  dict(start="2011-05-01", end="2011-12-31", ref="2011-08-05", hyp=["C","common"],type="crisis"),
    "ChinaDeval":     dict(start="2015-06-01", end="2015-10-31", ref="2015-08-11", hyp=["common","C"],type="crisis"),
    "Jan2016":        dict(start="2015-12-01", end="2016-03-31", ref="2016-01-20", hyp=["common","C"],type="crisis"),
    "Volmageddon":    dict(start="2017-12-01", end="2018-03-31", ref="2018-02-05", hyp=["V","E"],   type="crisis"),
    "Q4_2018":        dict(start="2018-09-01", end="2019-01-31", ref="2018-12-24", hyp=["R","E","common"],type="crisis"),
    "COVID":          dict(start="2019-12-01", end="2020-05-31", ref="2020-03-23", hyp=["exogenous","abstain"],type="negative"),
    "Rates2022":      dict(start="2021-11-01", end="2022-12-31", ref="2022-06-13", hyp=["R"],      type="crisis"),
    "Banking2023":    dict(start="2023-01-01", end="2023-06-30", ref="2023-03-10", hyp=["C"],      type="crisis"),
    "CalmI":          dict(start="2013-06-01", end="2014-12-31", ref=None,         hyp=["abstain","common"],type="calm"),
    "CalmII":         dict(start="2017-01-01", end="2017-12-31", ref=None,         hyp=["abstain","common"],type="calm"),
}

# ---- frozen constants (mirror the estimator; used only for windowing/features) ----
W = 200
ZWIN = 252          # trailing standardization window
STEP = 5            # rolling step (trading days) for the timeline
NBOOT = 12
SRC2LAB = {"C": "credit_to_equity", "V": "vol_to_equity", "R": "mechanical_cascade"}
CASCADE = ("credit_to_equity", "vol_to_equity", "mechanical_cascade")

# ============================================================================
# 3. STATE CONSTRUCTION
# ============================================================================
def build_raw_state(close: pd.DataFrame, representation="A", rvol_k=10):
    """Map each admitted series to a persistent state column per the pre-registered
    transform. Returns (state_df, layer_of_col)."""
    cols = {}; layer_of = {}
    derived = _derive(close)
    # base tickers
    for tk, (layer, kind) in DATA_DICT.items():
        if tk not in close.columns:
            continue
        s = close[tk].astype(float)
        if kind == "price":
            if representation == "A":
                x = np.log(s)
            else:  # B: realized vol of log-returns
                r = np.log(s).diff()
                x = r.rolling(rvol_k).std() * np.sqrt(252)
        else:  # yield/level
            x = s
        cols[tk] = x; layer_of[tk] = layer
    # derived columns
    for nm, (layer, kind, series) in derived.items():
        cols[nm] = series.astype(float); layer_of[nm] = layer
    state = pd.DataFrame(cols).sort_index()
    return state, layer_of


def standardize_trailing(state: pd.DataFrame, zwin=ZWIN):
    """Per-column z-score using a trailing window (no look-ahead). NaN where
    insufficient history."""
    mu = state.rolling(zwin, min_periods=zwin // 2).mean()
    sd = state.rolling(zwin, min_periods=zwin // 2).std()
    return (state - mu) / sd.replace(0, np.nan)


def make_idx(columns, layer_of, use_layers=("E", "C", "R", "V")):
    idx = {}
    cols = list(columns)
    for L in use_layers:
        members = [i for i, c in enumerate(cols) if layer_of.get(c) == L]
        if members:
            idx[L] = np.array(members)
    return idx


def global_layer_map(close):
    """Layer label for every base + derived column (for baselines)."""
    lo = {tk: DATA_DICT[tk][0] for tk in DATA_DICT if tk in close.columns}
    for nm, (layer, kind, series) in _derive(close).items():
        lo[nm] = layer
    return lo


def admit_and_build(close, ep_start, ep_end, representation, use_layers,
                    min_obs=W + ZWIN, buffer_years=3):
    """PRE-REGISTERED ADMISSION (Section 3), applied per episode so each era uses
    exactly the series that existed then. A series is admitted iff it has >= W+ZWIN
    valid observations inside the buffered slice [start - buffer_years, end]; dead or
    too-short columns are dropped (so a single all-NaN column cannot poison the panel).
    Returns (Zstd, idx, layer_of, state_raw, slice_close, dropped)."""
    cstart = pd.Timestamp(ep_start) - pd.DateOffset(years=buffer_years)
    sl = close.loc[cstart:pd.Timestamp(ep_end)].copy()
    keep, dropped = [], {}
    for c in sl.columns:
        n = int(sl[c].notna().sum())
        if n >= min_obs:
            keep.append(c)
        else:
            dropped[c] = n
    sl = sl[keep].ffill(limit=3)                 # bridge <=3-day gaps, then per-window mask drops the rest
    state_raw, layer_of = build_raw_state(sl, representation=representation)
    Zstd = standardize_trailing(state_raw)
    idx = make_idx(Zstd.columns, layer_of, use_layers=use_layers)
    return Zstd, idx, layer_of, state_raw, sl, dropped


# ============================================================================
# 4. WINDOW FEATURES + DIAGNOSTICS (diagnostics are READ-ONLY estimator internals)
# ============================================================================
def window_features(Zwin):
    dZ = np.diff(Zwin, axis=0); nrm = np.linalg.norm(dZ, axis=1)
    jr = float(nrm.max() / (np.median(nrm) + 1e-9))
    def share(w):
        C = np.cov(np.diff(w, axis=0).T); e = np.linalg.eigvalsh(C); return float(e[-1] / (e.sum() + 1e-9))
    half = len(Zwin) // 2
    pj = float(share(Zwin[half:]) - share(Zwin[:half]))
    return jr, pj


def diagnostics(Zwin, idx, tau=2.9, rho_star=0.75):
    """breadth, cscore, per-layer purged persistence — frozen estimator internals."""
    breadth = float(CE.pc_breadths(Zwin, idx, Kmax=6)[0]["breadth"])
    U, _, _ = CE.breadth_gated_purge(Zwin, idx, tau)
    facs = {k: CE._layer_top_factor(U, idx, k) for k in idx}
    rho = {k: (float(np.corrcoef(facs[k][:-1], facs[k][1:])[0, 1]) if np.std(facs[k]) > 1e-9 else 0.0)
           for k in idx}
    # cscore over available layers
    keys = list(idx); vals = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            vals.append(CR._innov_corr(facs[keys[i]], facs[keys[j]]))
    cscore = float(np.mean(vals)) if vals else 0.0
    return breadth, cscore, rho


def score_window(Zwin, idx, seed):
    jr, pj = window_features(Zwin)
    r = CR.classify_robust(Zwin, idx, jump_ratio=jr, pca_jump=pj, nboot=NBOOT, seed=seed)
    breadth, cscore, rho = diagnostics(Zwin, idx)
    tot = sum(r["label_dist"].values()) or 1
    # per-layer source probability from bootstrap cascade votes
    src_prob = {L: r["source_layers"].get(L, 0) / tot for L in ("C", "R", "V", "E")}
    rec = dict(label=r["label"], source=str(r["source"]), conf=r["conf"], casc_frac=r["casc_frac"],
               jr=jr, pca_jump=pj, breadth=breadth, cscore=cscore,
               rho_E=rho.get("E", np.nan), rho_C=rho.get("C", np.nan),
               rho_R=rho.get("R", np.nan), rho_V=rho.get("V", np.nan),
               p_abstain=r["label_dist"].get("abstain", 0) / tot,
               p_common=r["label_dist"].get("common_factor", 0) / tot,
               src_C=src_prob["C"], src_R=src_prob["R"], src_V=src_prob["V"], src_E=src_prob["E"],
               label_dist=r["label_dist"])
    return rec


# ============================================================================
# 5. ROLLING SCORES OVER AN EPISODE
# ============================================================================
def rolling_episode(Zstd: pd.DataFrame, idx, dates, t0, t1, step=STEP):
    """Score windows whose END date lies in [t0,t1]. Returns DataFrame indexed by end-date."""
    arr = Zstd.values
    valid_end = np.where(~np.isnan(arr).any(axis=1))[0]
    recs = []
    ends = [e for e in valid_end if (e - W + 1) >= 0 and t0 <= dates[e] <= t1]
    for e in ends[::step]:
        win = arr[e - W + 1:e + 1]
        if win.shape[0] < W or np.isnan(win).any():
            continue
        seed = int(pd.Timestamp(dates[e]).value % 100000)
        rec = score_window(win, idx, seed); rec["date"] = dates[e]
        recs.append(rec)
    df = pd.DataFrame(recs)
    if not df.empty:
        df = df.set_index("date")
    return df


# ============================================================================
# 6. NULL CONTROLS  (run the SAME frozen estimator on surrogates)
# ============================================================================
def _phase_randomize(X, joint, rng):
    """Phase-randomize columns. joint=True applies one shared random phase rotation
    (preserves cross-correlation); joint=False randomizes each column independently."""
    n, m = X.shape
    F = np.fft.rfft(X, axis=0)
    amp = np.abs(F); ph = np.angle(F)
    k = F.shape[0]
    if joint:
        rphi = rng.uniform(0, 2 * np.pi, size=k); rphi[0] = 0
        newF = amp * np.exp(1j * (ph + rphi[:, None]))
    else:
        rphi = rng.uniform(0, 2 * np.pi, size=(k, m)); rphi[0, :] = 0
        newF = amp * np.exp(1j * rphi)
    Y = np.fft.irfft(newF, n=n, axis=0)
    return Y


def _static_surrogate(X, rng):
    C = np.cov(X.T); L = np.linalg.cholesky(C + 1e-10 * np.eye(C.shape[0]))
    return (L @ rng.standard_normal((C.shape[0], X.shape[0]))).T + X.mean(0)


def _block_shuffle(X, rng, block=20):
    n = X.shape[0]; nb = int(np.ceil(n / block))
    order = rng.permutation(nb)
    out = np.vstack([X[b * block:(b + 1) * block] for b in order])[:n]
    return out


def _jump_surrogate(X, rng):
    Y = _static_surrogate(X, rng)  # calm-ish
    t = rng.integers(W // 4, 3 * W // 4)
    Y[t] += 6.0 * Y.std(0) * np.sign(rng.standard_normal(Y.shape[1]))
    return Y


def control_battery(Zstd, idx, dates, t0, t1, step=STEP * 3, seed0=7):
    """Sustained-cascade rate of the frozen estimator on each surrogate type."""
    arr = Zstd.values
    valid_end = np.where(~np.isnan(arr).any(axis=1))[0]
    ends = [e for e in valid_end if (e - W + 1) >= 0 and t0 <= dates[e] <= t1][::step]
    from collections import Counter
    out = {c: {"casc": 0, "n": 0, "labels": Counter()} for c in
           ["phase_indep", "phase_joint", "static", "block", "jump"]}
    for j, e in enumerate(ends):
        win = arr[e - W + 1:e + 1]
        if win.shape[0] < W or np.isnan(win).any():
            continue
        rng = np.random.default_rng(seed0 + e)
        surr = {"phase_indep": _phase_randomize(win, False, rng),
                "phase_joint": _phase_randomize(win, True, rng),
                "static": _static_surrogate(win, rng),
                "block": _block_shuffle(win, rng),
                "jump": _jump_surrogate(win, rng)}
        for c, S in surr.items():
            jr, pj = window_features(S)
            r = CR.classify_robust(S, idx, jump_ratio=jr, pca_jump=pj, nboot=NBOOT, seed=seed0 + e)
            out[c]["n"] += 1
            out[c]["labels"][r["label"]] += 1
            if r["label"] in CASCADE or r["label"] == "multi_source":
                out[c]["casc"] += 1
    for c in out:
        out[c]["rate"] = out[c]["casc"] / out[c]["n"] if out[c]["n"] else float("nan")
        out[c]["modal"] = out[c]["labels"].most_common(1)[0][0] if out[c]["labels"] else None
        out[c]["labels"] = dict(out[c]["labels"])
    # GATE controls (must be <10%): static + block.  CHARACTERIZATION/positive: phase_*, jump.
    out["_gate_max"] = max([out["static"]["rate"], out["block"]["rate"]])
    return out


# ============================================================================
# 7. BASELINES
# ============================================================================
def baselines(close, state_raw, layer_of, dates_idx):
    """Coincident stress baselines (not attribution)."""
    out = {}
    rets = np.log(close).diff()
    eq = [c for c in close.columns if layer_of.get(c) == "E"]
    if eq:
        out["equity_rvol"] = rets[eq].rolling(20).std().mean(axis=1) * np.sqrt(252)
        eqpx = close[eq].mean(axis=1)
        out["equity_drawdown"] = eqpx / eqpx.cummax() - 1.0
    allc = [c for c in close.columns if layer_of.get(c) in ("E", "C", "R", "V")]
    if len(allc) >= 3:
        def avgcorr(x):
            c = np.corrcoef(x.T); iu = np.triu_indices_from(c, 1); return np.nanmean(c[iu])
        # rolling average pairwise correlation
        ac = []
        R = rets[allc].values
        for i in range(len(R)):
            if i < 60:
                ac.append(np.nan); continue
            seg = R[i - 60:i]
            if np.isnan(seg).any():
                ac.append(np.nan); continue
            c = np.corrcoef(seg.T); iu = np.triu_indices_from(c, 1); ac.append(float(np.nanmean(c[iu])))
        out["avg_pair_corr"] = pd.Series(ac, index=rets.index)
        # PC1 share rolling
        p1 = []
        for i in range(len(R)):
            if i < 60:
                p1.append(np.nan); continue
            seg = R[i - 60:i]
            if np.isnan(seg).any():
                p1.append(np.nan); continue
            e = np.linalg.eigvalsh(np.cov(seg.T)); p1.append(float(e[-1] / e.sum()))
        out["pc1_share"] = pd.Series(p1, index=rets.index)
    if "CRED_SPR_LQD_HYG" in state_raw.columns:
        out["credit_spread"] = state_raw["CRED_SPR_LQD_HYG"]
    if "^VIX" in close.columns:
        out["vix"] = close["^VIX"]
    return out


def baseline_cross_dates(bl, t0, t1, q=0.90):
    """First date in [t0,t1] each baseline crosses its in-range q-quantile."""
    rows = {}
    for name, s in bl.items():
        s2 = s[(s.index >= t0) & (s.index <= t1)].dropna()
        if s2.empty:
            rows[name] = None; continue
        thr = s2.quantile(q if name != "equity_drawdown" else 1 - q)
        if name == "equity_drawdown":
            hit = s2[s2 <= thr]
        else:
            hit = s2[s2 >= thr]
        rows[name] = (hit.index[0].strftime("%Y-%m-%d") if not hit.empty else None)
    return rows


# ============================================================================
# 8. EPISODE EVALUATION (timeline + summary)
# ============================================================================
def summarize_episode(df, ep):
    """Modal source over the pre-reference run-up; abstention; timing."""
    if df.empty:
        return dict(modal_label="NO_DATA", modal_source=None, abstain_frac=np.nan,
                    common_frac=np.nan, mean_cscore=np.nan, mean_breadth=np.nan, src_conf=np.nan,
                    first_source_date=None, lead_days=np.nan, n_windows=0, modal_label_share=np.nan)
    ref = ep.get("ref")
    run = df[df.index <= pd.Timestamp(ref)] if ref else df
    if run.empty:
        run = df
    labs = run["label"].tolist()
    from collections import Counter
    modal_label, mc = Counter(labs).most_common(1)[0]
    casc = run[run["label"].isin(CASCADE)]
    modal_source = None; first_date = None; lead = np.nan
    if not casc.empty:
        modal_source = Counter(casc["source"]).most_common(1)[0][0]
        same = casc[casc["source"] == modal_source]
        first_date = same.index[0]
        if ref:
            lead = (pd.Timestamp(ref) - first_date).days
        first_date = first_date.strftime("%Y-%m-%d")
    return dict(modal_label=modal_label, modal_source=modal_source,
                abstain_frac=float(np.mean([l == "abstain" for l in labs])),
                common_frac=float(np.mean([l == "common_factor" for l in labs])),
                mean_cscore=float(run["cscore"].mean()), mean_breadth=float(run["breadth"].mean()),
                src_conf=float(casc["conf"].mean()) if not casc.empty else np.nan,
                first_source_date=first_date, lead_days=lead, n_windows=int(len(df)),
                modal_label_share=float(mc / len(labs)))


def score_consistency(summary, ep):
    hyp = ep["hyp"]; lab = summary["modal_label"]; src = summary["modal_source"]
    # map label to a tag
    tag = "abstain" if lab == "abstain" else ("common" if lab == "common_factor"
          else ("exogenous" if lab == "exogenous_jump" else (src if src in ("C", "R", "V", "E") else lab)))
    if tag in hyp:
        return "match"
    if "common" in hyp and tag in ("abstain", "common"):
        return "partial"
    if "abstain" in hyp and tag in ("abstain", "common"):
        return "partial"
    if tag == "abstain":
        return "abstain"
    return "mismatch"


# ============================================================================
# 9. FIGURES
# ============================================================================
def fig_timeline(df, ep, name, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if df.empty:
        return
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                           gridspec_kw=dict(height_ratios=[2.2, 1]))
    C = {"src_C": "#c44536", "src_R": "#2a6f97", "src_V": "#6a4c93", "src_E": "#a1a1a1"}
    for col, lab in [("src_C", "credit"), ("src_R", "rates"), ("src_V", "vol"), ("src_E", "equity")]:
        ax[0].plot(df.index, df[col], lw=2, color=C[col], label=lab)
    ax[0].plot(df.index, df["p_abstain"], lw=1.6, ls="--", color="black", label="abstain")
    ax[0].plot(df.index, df["p_common"], lw=1.4, ls=":", color="#2a9d8f", label="common")
    if ep.get("ref"):
        for a in ax: a.axvline(pd.Timestamp(ep["ref"]), color="crimson", lw=1.4, alpha=0.7)
        ax[0].annotate("reference", xy=(pd.Timestamp(ep["ref"]), 0.95), fontsize=8, color="crimson")
    ax[0].set_ylim(-0.03, 1.03); ax[0].set_ylabel("source / state probability")
    ax[0].legend(ncol=6, fontsize=8, frameon=False, loc="upper left")
    ax[0].set_title(f"LCP source-layer timeline — {name}  (frozen estimator, rep A, W={W})",
                    fontsize=11, fontweight="bold")
    for k, c in [("rho_C", "#c44536"), ("rho_R", "#2a6f97"), ("rho_V", "#6a4c93"), ("rho_E", "#a1a1a1")]:
        ax[1].plot(df.index, df[k], lw=1.4, color=c, label=k.replace("rho_", "ρ "))
    ax[1].axhline(0.75, color="black", ls="--", lw=1.0, label="ρ*=0.75 gate")
    ax[1].plot(df.index, df["cscore"], lw=1.4, color="#e09f3e", label="cscore")
    ax[1].axhline(0.16, color="#e09f3e", ls=":", lw=1.0)
    ax[1].set_ylabel("persistence / cscore"); ax[1].legend(ncol=6, fontsize=7.5, frameon=False)
    ax[1].set_xlabel("date")
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


def fig_calm_null(calm_dfs, controls, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    names = list(calm_dfs.keys())
    casc = [float(np.mean([l in CASCADE or l == "multi_source" for l in d["label"]])) if not d.empty else np.nan
            for d in calm_dfs.values()]
    abst = [float(np.mean([l == "abstain" for l in d["label"]])) if not d.empty else np.nan
            for d in calm_dfs.values()]
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, casc, 0.4, color="#c44536", label="false-cascade")
    ax[0].bar(x + 0.2, abst, 0.4, color="#8d99ae", label="abstain")
    ax[0].axhline(0.10, color="black", ls="--", lw=1.2)
    ax[0].set_xticks(x); ax[0].set_xticklabels(names); ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Real-data null (calm baselines)", fontweight="bold"); ax[0].legend(frameon=False)
    # control rates aggregated
    if controls:
        ctypes = ["static", "block", "phase_joint", "phase_indep", "jump"]
        rates = [np.nanmean([controls[ep][c]["rate"] for ep in controls if c in controls[ep] and isinstance(controls[ep].get(c), dict)]) for c in ctypes]
        cols = ["#2a9d8f", "#2a9d8f", "#e09f3e", "#c44536", "#8d99ae"]  # gates green, char amber/red
        ax[1].bar(ctypes, rates, color=cols)
        ax[1].axhline(0.10, color="black", ls="--", lw=1.2, label="10% gate (static/block only)")
        ax[1].set_ylim(0, max(0.3, (np.nanmax(rates) * 1.2) if len(rates) else 0.3))
        ax[1].set_title("Controls: GATES (green, want<10%) vs characterization", fontweight="bold")
        ax[1].legend(frameon=False, fontsize=8)
        for t in ax[1].get_xticklabels(): t.set_rotation(20)
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


# ============================================================================
# 10. DOWNLOAD
# ============================================================================
def download_close(tickers, start, end):
    """Robust adjusted-close download across yfinance versions. Missing/failed tickers
    are simply absent (handled downstream by admission)."""
    import yfinance as yf
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no data — check connectivity / date range.")
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = list(raw.columns.get_level_values(0))
        field = "Close" if "Close" in lvl0 else ("Adj Close" if "Adj Close" in lvl0 else lvl0[0])
        close = raw[field].copy()
    else:
        col = "Close" if "Close" in raw.columns else ("Adj Close" if "Adj Close" in raw.columns else raw.columns[0])
        close = raw[[col]].copy()
        close.columns = [tickers[0] if isinstance(tickers, (list, tuple)) else tickers]
    close = close.dropna(how="all")
    got = [c for c in close.columns if close[c].notna().any()]
    if len(got) < 6:
        raise RuntimeError(f"only {len(got)} tickers returned usable data: {got}. "
                           f"Check connectivity; Yahoo may be rate-limiting.")
    print(f"  downloaded usable series: {len(got)} / {len(tickers)} requested")
    return close


# ============================================================================
# 11. SYNTHETIC SMOKE (offline pipeline validation)
# ============================================================================
def synthetic_close(seed=0):
    """Fabricate a daily close panel: long calm stretch + one credit-led crisis,
    matching the column schema so the SAME pipeline runs end to end."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2012-01-01", "2018-12-31")
    T = len(days)
    # market factor (broad)
    f = np.cumsum(0.0004 + 0.01 * rng.standard_normal(T))
    def price(beta, idio, drift=0.0003):
        r = drift + beta * np.diff(np.concatenate([[0], f])) + idio * rng.standard_normal(T)
        return 100 * np.exp(np.cumsum(r))
    close = pd.DataFrame(index=days)
    for tk, b in [("SPY", 1.0), ("QQQ", 1.1), ("IWM", 1.2), ("XLF", 1.3), ("XLK", 1.05)]:
        close[tk] = price(b, 0.008)
    for tk, b in [("LQD", 0.3), ("HYG", 0.5), ("JNK", 0.55)]:
        close[tk] = price(b, 0.004, drift=0.0002)
    for tk, b in [("SHY", -0.05), ("IEF", -0.2), ("TLT", -0.5)]:
        close[tk] = price(b, 0.004, drift=0.0001)
    close["^TNX"] = 2.0 + np.cumsum(0.01 * rng.standard_normal(T))
    close["^IRX"] = 1.0 + np.cumsum(0.008 * rng.standard_normal(T))
    vix = 15 + 5 * np.abs(rng.standard_normal(T))
    # inject a credit-led crisis: credit spread widens persistently first, then equity vol + VIX
    cstart = days.get_loc(pd.Timestamp("2016-01-04"))
    for i in range(cstart, min(cstart + 120, T)):
        k = (i - cstart)
        # credit destabilizes first (HYG/JNK fall persistently from k=0)
        close.loc[days[i], "HYG"] *= np.exp(-0.0016 * k / 120 * min(k, 120))
        close.loc[days[i], "JNK"] *= np.exp(-0.0018 * k / 120 * min(k, 120))
        # equity vol + VIX rise only after a lag (k>40)
        if k > 40:
            close.iloc[i, [close.columns.get_loc(c) for c in ["SPY", "QQQ", "IWM", "XLF", "XLK"]]] *= \
                np.exp(-0.0010 * (k - 40))
            vix[i] += 0.6 * (k - 40)
    close["^VIX"] = vix
    close["^VVIX"] = 90 + 0.8 * (vix - 15) + 5 * np.abs(rng.standard_normal(T))
    return close


# ============================================================================
# 12. MAIN
# ============================================================================
def file_hashes():
    h = {}
    for f in ["lcp_core.py", "cfp_estimator.py", "cfp_robust.py", "lcp_phase3a.py"]:
        if os.path.exists(f):
            h[f] = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    return h


def run(mode, out, start, end, representation, use_fx):
    os.makedirs(out, exist_ok=True)
    manifest = dict(mode=mode, representation=representation, W=W, ZWIN=ZWIN, STEP=STEP,
                    NBOOT=NBOOT, run_utc=dt.datetime.utcnow().isoformat(),
                    estimator_hashes=file_hashes(), use_fx=use_fx)

    if mode == "synthetic_smoke":
        close = synthetic_close()
        episodes = {"SmokeCrisis": dict(start="2015-09-01", end="2016-06-30", ref="2016-02-15",
                                        hyp=["C"], type="crisis"),
                    "SmokeCalm": dict(start="2013-06-01", end="2014-12-31", ref=None,
                                      hyp=["abstain", "common"], type="calm")}
        manifest["note"] = "offline synthetic pipeline test"
    else:
        tickers = CORE_TICKERS + (FX_TICKERS if use_fx else [])
        print(f"downloading {len(tickers)} tickers {start}..{end} ...")
        close = download_close(tickers, start, end)
        episodes = EPISODES
        manifest["tickers_downloaded"] = list(close.columns)

    use_layers = ("E", "C", "R", "V") + (("FX",) if use_fx else ())
    manifest["frozen_layer_constraint"] = ("estimator scores only E/C/R/V as sources; "
                                           "F/L/FX excluded as source layers")
    glo = global_layer_map(close)
    bl = baselines(close.ffill(limit=3), build_raw_state(close.ffill(limit=3), "A")[0], glo, close.index)
    results = {"manifest": manifest, "episodes": {}}
    event_rows, consist_rows, neg_rows, abst_rows, base_rows, fail_rows = [], [], [], [], [], []
    calm_dfs = {}; controls_all = {}; per_ep_layers = {}

    # ----- score episodes (calm first as the real-data null) -----
    order = sorted(episodes, key=lambda e: 0 if episodes[e]["type"] == "calm" else 1)
    for name in order:
        ep = episodes[name]
        t0, t1 = pd.Timestamp(ep["start"]), pd.Timestamp(ep["end"])
        print(f"\n=== {name} ({ep['type']}) {ep['start']}..{ep['end']} ===")
        # PER-EPISODE admission + state build (so each era uses all then-available series)
        Zstd, idx, layer_of, state_raw, sl, dropped = admit_and_build(
            close, ep["start"], ep["end"], representation, use_layers)
        dates = Zstd.index
        layers_obs = {L: int(len(idx.get(L, []))) for L in use_layers}
        per_ep_layers[name] = dict(layers=layers_obs, dropped=dropped,
                                   columns={c: layer_of.get(c) for c in Zstd.columns})
        print(f"  layers: {layers_obs}  (dropped {len(dropped)} short/dead cols)")
        # FROZEN ESTIMATOR needs all of E/C/R/V present; if not, skip episode (do not crash)
        missing = [L for L in ("E", "C", "R", "V") if len(idx.get(L, [])) < 1]
        if missing:
            print(f"  SKIP: layers {missing} unobservable for this era.")
            summ = summarize_episode(pd.DataFrame(), ep)
            results["episodes"][name] = dict(summary=summ, consistency="abstain",
                                             controls={}, baseline_cross={}, timeline=[],
                                             layers=layers_obs, skipped_layers=missing)
            fail_rows.append(dict(episode=name, kind="layer_unobservable",
                                  detail=f"missing={missing} layers={layers_obs}"))
            event_rows.append(dict(episode=name, type=ep["type"], **{k: summ[k] for k in
                              ["modal_label", "modal_source", "abstain_frac", "common_frac",
                               "mean_cscore", "mean_breadth", "src_conf", "first_source_date",
                               "lead_days", "n_windows", "modal_label_share"]}))
            continue

        df = rolling_episode(Zstd, idx, dates, t0, t1, step=STEP)
        summ = summarize_episode(df, ep)
        cons = score_consistency(summ, ep)
        ctrl = control_battery(Zstd, idx, dates, t0, t1)
        controls_all[name] = ctrl
        bx = baseline_cross_dates(bl, t0, t1)
        print(f"  modal_label={summ['modal_label']} source={summ['modal_source']} "
              f"abstain={summ['abstain_frac']:.2f} common={summ['common_frac']:.2f} "
              f"cscore={summ['mean_cscore']:.3f} breadth={summ['mean_breadth']:.2f} n={summ['n_windows']} -> {cons}")
        print(f"  GATE controls (static/block, want<.10): static={ctrl['static']['rate']:.2f} block={ctrl['block']['rate']:.2f}")
        print(f"  CHAR controls: phase_joint={ctrl['phase_joint']['rate']:.2f} "
              f"phase_indep={ctrl['phase_indep']['rate']:.2f}(->{ctrl['phase_indep']['modal']}) "
              f"jump->{ctrl['jump']['modal']}")

        results["episodes"][name] = dict(summary=summ, consistency=cons, controls=ctrl,
                                         baseline_cross=bx, layers=layers_obs,
                                         timeline=(df.reset_index().assign(
                                             date=lambda d: d["date"].astype(str)).drop(
                                             columns=["label_dist"]).to_dict("records")
                                             if not df.empty else []))
        event_rows.append(dict(episode=name, type=ep["type"], **{k: summ[k] for k in
                          ["modal_label", "modal_source", "abstain_frac", "common_frac",
                           "mean_cscore", "mean_breadth", "src_conf", "first_source_date",
                           "lead_days", "n_windows", "modal_label_share"]}))
        consist_rows.append(dict(episode=name, hypothesis="|".join(ep["hyp"]),
                                 modal_label=summ["modal_label"], modal_source=summ["modal_source"],
                                 consistency=cons))
        abst_rows.append(dict(episode=name, type=ep["type"], abstain_frac=summ["abstain_frac"],
                              common_frac=summ["common_frac"]))
        base_rows.append(dict(episode=name, lcp_source_onset=summ["first_source_date"], **bx))
        for c in ["static", "block"]:  # the validity GATES
            if ctrl[c]["rate"] is not None and ctrl[c]["rate"] >= 0.10:
                fail_rows.append(dict(episode=name, kind=f"gate_control:{c}", detail=f"casc_rate={ctrl[c]['rate']:.2f}"))
        if ep["type"] == "calm":
            calm_dfs[name] = df
            crate = float(np.mean([l in CASCADE or l == "multi_source" for l in df["label"]])) if not df.empty else np.nan
            if not (crate < 0.10):
                fail_rows.append(dict(episode=name, kind="calm_null", detail=f"false_casc={crate:.2f}"))
        if ep["type"] == "negative":
            run = df[df.index <= pd.Timestamp(ep["ref"])] if (not df.empty and ep.get("ref")) else df
            pre_casc = float(np.mean([l in CASCADE for l in run["label"]])) if not run.empty else np.nan
            neg_rows.append(dict(episode=name, pre_ref_cascade_frac=pre_casc,
                                 label_at_ref=(df.iloc[(df.index <= pd.Timestamp(ep["ref"])).sum() - 1]["label"]
                                               if (not df.empty and (df.index <= pd.Timestamp(ep["ref"])).any())
                                               else None)))
            if not np.isnan(pre_casc) and pre_casc >= 0.20:
                fail_rows.append(dict(episode=name, kind="negative_control",
                                      detail=f"sustained_pre_cascade={pre_casc:.2f}"))
        if cons in ("mismatch",) or summ["modal_label"] == "NO_DATA":
            fail_rows.append(dict(episode=name, kind="prior_mismatch_or_nodata",
                                  detail=f"label={summ['modal_label']} src={summ['modal_source']} hyp={ep['hyp']}"))
        # figures
        fig_timeline(df, ep, name, os.path.join(out, f"timeline_{name}.png"))

    fig_calm_null(calm_dfs, controls_all, os.path.join(out, "calm_null.png"))

    # ----- robustness arms (reference-date window per crisis episode) -----
    print("\n=== robustness arms (reference-window modal source) ===")
    rob_rows = []
    for name in [e for e in episodes if episodes[e]["type"] == "crisis"]:
        ep = episodes[name]; ref = pd.Timestamp(ep["ref"])
        arms = {}
        for repB in ["A", "B"]:
            zz, ix, lo, _, _, _ = admit_and_build(close, ep["start"], ep["end"], repB, use_layers)
            if any(len(ix.get(L, [])) < 1 for L in ("E", "C", "R", "V")):
                continue
            for Wv in [150, 200, 250]:
                arr = zz.values; ar_dates = zz.index
                cand = np.where((~np.isnan(arr).any(1)) & (ar_dates <= ref))[0]
                cand = [e for e in cand if e - Wv + 1 >= 0]
                if not cand:
                    continue
                e = cand[-1]; win = arr[e - Wv + 1:e + 1]
                if np.isnan(win).any():
                    continue
                jr, pj = window_features(win)
                r = CR.classify_robust(win, ix, jump_ratio=jr, pca_jump=pj, nboot=NBOOT, seed=int(ref.value % 99999))
                arms[f"rep{repB}_W{Wv}"] = (r["label"], str(r["source"]))
        prim = arms.get("repA_W200", (None, None))
        agree = np.mean([1.0 if v[1] == prim[1] and v[0] == prim[0] else 0.0 for v in arms.values()]) if arms else np.nan
        rob_rows.append(dict(episode=name, primary_label=prim[0], primary_source=prim[1],
                             arm_agreement=float(agree), n_arms=len(arms),
                             arms=json.dumps({k: list(v) for k, v in arms.items()})))
        print(f"  {name}: primary={prim} agreement={agree:.2f} over {len(arms)} arms")
    results["robustness"] = rob_rows
    manifest["per_episode_availability"] = per_ep_layers

    # ----- write outputs -----
    pd.DataFrame(event_rows).to_csv(os.path.join(out, "event_table.csv"), index=False)
    pd.DataFrame(consist_rows).to_csv(os.path.join(out, "source_consistency.csv"), index=False)
    pd.DataFrame(neg_rows).to_csv(os.path.join(out, "negative_controls.csv"), index=False)
    pd.DataFrame(abst_rows).to_csv(os.path.join(out, "abstention.csv"), index=False)
    pd.DataFrame(base_rows).to_csv(os.path.join(out, "baseline_comparison.csv"), index=False)
    pd.DataFrame(rob_rows).to_csv(os.path.join(out, "robustness.csv"), index=False)
    pd.DataFrame(fail_rows).to_csv(os.path.join(out, "failure_ledger.csv"), index=False)
    with open(os.path.join(out, "phase3a_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    with open(os.path.join(out, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=float)

    # ----- verdict scaffold (descriptive; final call is human in 3B) -----
    print("\n===== PRE-REGISTERED CHECK SCAFFOLD =====")
    def get(name): return results["episodes"].get(name, {}).get("summary", {})
    calm_ok = all((np.mean([l in CASCADE or l == "multi_source" for l in calm_dfs[c]["label"]]) < 0.10)
                  for c in calm_dfs if not calm_dfs[c].empty)
    ctrl_ok = all((controls_all[ep]["static"]["rate"] < 0.10 and controls_all[ep]["block"]["rate"] < 0.10)
                  for ep in controls_all)
    checks = {
        "calm_real_data_null_clean(<10% false cascade)": bool(calm_ok),
        "validity_controls_clean(static+block<10%)": bool(ctrl_ok),
        "GFC_credit_not_after_equity": get("GFC").get("modal_source") == "C",
        "Volmageddon_vol_or_eqfb": get("Volmageddon").get("modal_source") in ("V", "E")
                                   or get("Volmageddon").get("modal_label") == "equity_feedback",
        "COVID_no_sustained_pre_cascade": (next((r["pre_ref_cascade_frac"] for r in neg_rows
                                            if r["episode"] == "COVID"), 1.0) or 1.0) < 0.20,
        "Rates2022_rates_source": get("Rates2022").get("modal_source") == "R",
        "not_all_equity": len(set(get(e).get("modal_source") for e in episodes
                              if episodes[e]["type"] == "crisis")) > 1,
        "ambiguous_abstain(2011/2015/2016)": all(
            (get(e).get("abstain_frac", 0) + get(e).get("common_frac", 0)) >= 0.3
            for e in ["EuroDowngrade", "ChinaDeval", "Jan2016"] if get(e)),
    }
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'CHECK'}] {k}")
    results["check_scaffold"] = checks
    with open(os.path.join(out, "phase3a_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nwrote outputs to {out}/")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic_smoke", "download"], default="synthetic_smoke")
    ap.add_argument("--out", default="results_3A")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--representation", choices=["A", "B"], default="A")
    ap.add_argument("--use_fx", action="store_true")
    a = ap.parse_args()
    run(a.mode, a.out, a.start, a.end, a.representation, a.use_fx)
