"""
LCP Phase 2C — robustness / uncertainty layer on top of the frozen CFP-LAR estimator.

The 2B estimator (cfp_estimator.classify_cfp) returns a single label per window.
Phase 2C wraps it in a bootstrap-stability decision that makes ABSTENTION and
MULTI-SOURCE first-class outputs:

  * the window is perturbed nboot ways (contiguous sub-windows + small additive noise);
  * classify_cfp is run on each perturbation;
  * a confident label is emitted only if the vote is stable;
  * if cascade votes split across two layers -> MULTI_SOURCE;
  * if nothing is stable -> ABSTAIN (uncertainty).

No change to the underlying estimator, no Schur, no directional/causal claim.
"""
import numpy as np
from collections import Counter
from cfp_estimator import classify_cfp

CASCADE_LABELS = ("credit_to_equity", "vol_to_equity", "mechanical_cascade")
SRC_TO_LABEL = {"C": "credit_to_equity", "V": "vol_to_equity", "R": "mechanical_cascade"}


def _perturbations(win, nboot, rng, sub_frac=0.8, noise=0.10):
    out = [win]
    W = win.shape[0]
    L = max(int(sub_frac * W), 50)
    for _ in range(nboot):
        if rng.random() < 0.5 and W - L > 1:
            st = int(rng.integers(0, W - L + 1)); out.append(win[st:st + L])
        else:
            out.append(win + noise * win.std(0, keepdims=True) * rng.standard_normal(win.shape))
    return out


def classify_robust(win, idx, jump_ratio=0.0, pca_jump=0.0, tau_broad=2.9,
                    rho_destab=0.75, common_thr=0.16, nboot=12, seed=0, conf_hi=0.5):
    """Bootstrap the Phase 2C core (classify_core_2c) over sub-windows + noise.
    Emit a confident label only if the vote is stable; resolve a split between two
    source layers as MULTI_SOURCE; otherwise ABSTAIN (uncertainty)."""
    rng = np.random.default_rng(seed)
    votes = []
    for w in _perturbations(win, nboot, rng):
        votes.append(classify_core_2c(w, idx, jump_ratio=jump_ratio, pca_jump=pca_jump,
                                      tau_broad=tau_broad, rho_destab=rho_destab,
                                      common_thr=common_thr))
    labels = [v[0] for v in votes]; n = len(votes)
    lc = Counter(labels); modal, mc = lc.most_common(1)[0]; conf = mc / n
    src_layers = Counter(); casc_n = 0
    for lab, src in votes:
        if lab in CASCADE_LABELS:
            src_layers[src] += 1; casc_n += 1
        elif lab == "multi_source":
            casc_n += 1
            for s in (src or ()):
                src_layers[s] += 1
    casc_frac = casc_n / n
    info = dict(conf=float(conf), casc_frac=float(casc_frac),
                label_dist=dict(lc), source_layers=dict(src_layers))
    # 1) confident non-cascade modal label
    for L in ("common_factor", "exogenous_jump", "static_correlation", "equity_feedback"):
        if modal == L and conf >= conf_hi:
            return dict(label=L, source=("E" if L == "equity_feedback" else None), **info)
    # 2) cascade family is the plurality view
    if casc_frac >= conf_hi and src_layers:
        distinct = [s for s, c in src_layers.items() if c >= 0.30 * casc_n]
        if len(distinct) >= 2:
            return dict(label="multi_source", source=sorted(distinct), **info)
        s1, c1 = src_layers.most_common(1)[0]
        if c1 / casc_n >= 0.6:
            return dict(label=SRC_TO_LABEL[s1], source=s1, **info)
        return dict(label="abstain", source=None, **info)
    # 3) common factor as a strong minority
    if lc.get("common_factor", 0) / n >= 0.4 and casc_frac < 0.4:
        return dict(label="common_factor", source=None, **info)
    # 4) nothing stable
    return dict(label="abstain", source=None, **info)


# ---------------- Phase 2C core classifier (hot-layer + mutual-correlation) ----------------
from cfp_estimator import (pc_breadths as _pcb, breadth_gated_purge as _bgp,
                           _layer_top_factor as _ltf, source_combined as _srcc,
                           leads as _leads, ar1_innov as _ari)
from lcp_core import LAYERS as _LAY
import numpy as _np

def _hot_layers(win, idx, tau, rho_star):
    U, _, _ = _bgp(win, idx, tau)
    facs = {k: _ltf(U, idx, k) for k in _LAY}
    rho = {k: (float(_np.corrcoef(facs[k][:-1], facs[k][1:])[0, 1]) if _np.std(facs[k]) > 1e-9 else 0.0)
           for k in _LAY}
    hot = [k for k in _LAY if rho[k] > rho_star]
    return hot, facs, rho

def _innov_corr(fa, fb):
    a, b = _ari(fa), _ari(fb)
    n = min(len(a), len(b))
    if n < 5 or _np.std(a[:n]) < 1e-9 or _np.std(b[:n]) < 1e-9:
        return 0.0
    return abs(float(_np.corrcoef(a[:n], b[:n])[0, 1]))

def _common_innov_score(facs):
    """Mean pairwise prewhitened-innovation correlation across all layers.
    High => a shared contemporaneous shock survives in the residual (common factor)."""
    vals = [_innov_corr(facs[a], facs[b]) for i, a in enumerate(_LAY) for b in _LAY[i + 1:]]
    return float(_np.mean(vals)) if vals else 0.0

def classify_core_2c(win, idx, jump_ratio=0.0, pca_jump=0.0,
                     tau_broad=2.9, rho_destab=0.75, common_thr=0.16):
    """Phase 2C core. Purge broad factors, then read the residual:
      * residual still carries a broad shared innovation  -> common factor (S6, unpurged moderate factor)
      * >=2 independent hot non-equity layers             -> multi-source (S4)
      * exactly 1 hot non-equity layer                    -> single-source cascade (S1 post, DGP2/3/7)
      * a broad factor was purged and residual is quiet   -> common factor (DGP1)
      * equity-only persistence                           -> equity feedback
      * covariance shock only                             -> static; else abstain.
    All comovement on prewhitened innovations (kills spurious near-unit-root correlation)."""
    if jump_ratio > 4.0:
        return ("exogenous_jump", None)
    U, purged, info = _bgp(win, idx, tau_broad)
    purged_var = sum(d["var"] for d in purged)
    facs = {k: _ltf(U, idx, k) for k in _LAY}
    rho = {k: (float(_np.corrcoef(facs[k][:-1], facs[k][1:])[0, 1]) if _np.std(facs[k]) > 1e-9 else 0.0)
           for k in _LAY}
    hot = [k for k in _LAY if rho[k] > rho_destab]
    hotNE = [k for k in hot if k != "E"]
    cscore = _common_innov_score(facs)
    if cscore > common_thr:
        return ("common_factor", None)
    if len(hotNE) >= 2:
        return ("multi_source", tuple(sorted(hotNE)))
    if len(hotNE) == 1:
        s = hotNE[0]
        return ({"C": "credit_to_equity", "V": "vol_to_equity", "R": "mechanical_cascade"}[s], s)
    if purged_var > 0.05:
        return ("common_factor", None)
    if "E" in hot:
        return ("equity_feedback", "E")
    if pca_jump > 0.08:
        return ("static_correlation", None)
    return ("abstain", None)
