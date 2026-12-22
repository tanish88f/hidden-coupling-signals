"""
LCP Phase 2B — Common-Factor-Purged Layer-Aggregate Resolvent estimator (CFP-LAR).

Fixes the Phase 2A finite-sample failure with three moves:
  (1) BREADTH-GATED PURGE: remove only PCs that load BROADLY across layers
      (common/macro factors, participation ratio > tau); KEEP narrow PCs
      (a cascade's source mode lives in 2 layers, so it is preserved). This is
      the key: variance-based purging deletes the cascade (its source mode is the
      top-variance direction); breadth-based purging removes only the common factor.
  (2) LAYER-AGGREGATE residual VAR: compress each residual layer to r factors and
      estimate a low-dimensional VAR -> no thick-block Schur inverse (the 2A killer).
  (3) SURROGATE-CALIBRATED asymmetry: the raw transfer asymmetry of a small noisy
      VAR is meaningless; only its EXCESS over a direction-destroying surrogate
      (independent circular shifts per layer) counts. A common factor leaves
      symmetric/contemporaneous residual structure (not exceeded); a cascade leaves
      lagged directed structure (exceeded).

Source = dominant layer of the leading NARROW PC (clean), confirmed by the
residual-VAR dominant LEFT eigenvector.
"""
import numpy as np
from lcp_core import LAYERS, dominant_eigentriple

def _stdz(win):
    return (win - win.mean(0)) / (win.std(0) + 1e-9)

def pc_breadths(win, idx, Kmax=6):
    Zs = _stdz(win); U, S, Vt = np.linalg.svd(Zs, full_matrices=False)
    info = []
    for c in range(min(Kmax, len(S))):
        v = Vt[c]; p = np.array([np.sum(v[idx[k]] ** 2) for k in LAYERS]); p = p / p.sum()
        info.append(dict(pc=c, var=float(S[c] ** 2 / np.sum(S ** 2)),
                         breadth=float(1.0 / np.sum(p ** 2)),
                         layer=p, score=U[:, c] * S[c], load=v))
    return info

def breadth_gated_purge(win, idx, tau=2.5, Kmax=6):
    """Remove broadly-loading PCs (common factors). Return residual panel + purge log."""
    Zs = _stdz(win); info = pc_breadths(win, idx, Kmax)
    proj = np.zeros_like(Zs); purged = []
    for d in info:
        if d["breadth"] > tau:
            proj += np.outer(d["score"], d["load"])
            f = d["score"]; rho = float(np.corrcoef(f[:-1], f[1:])[0, 1]) if len(f) > 3 else np.nan
            purged.append(dict(pc=d["pc"], var=d["var"], breadth=d["breadth"], rho=rho))
    return Zs - proj, purged, info

def layer_resid_factors(U, idx, r=2):
    G, lo = [], []
    for k in LAYERS:
        M = U[:, idx[k]]; M = M - M.mean(0)
        if M.shape[1] == 0:
            continue
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        rr = min(r, vt.shape[0]); G.append(M @ vt[:rr].T); lo += [k] * rr
    return np.hstack(G), np.array(lo)

def fit_var(G, lam_rel=1e-2):
    Y = np.diff(G, axis=0); X = G[:-1]
    XtX = X.T @ X; lam = lam_rel * np.trace(XtX) / max(X.shape[1], 1)
    return (Y.T @ X) @ np.linalg.solve(XtX + lam * np.eye(X.shape[1]), np.eye(X.shape[1]))

def transfer_and_source(A, lo, s_shift=None):
    present = [k for k in LAYERS if (lo == k).any()]
    if s_shift is None:
        mr = float(np.max(np.linalg.eigvals(A).real)); s_shift = max(0.25, mr + 0.15)
    R = np.linalg.solve(s_shift * np.eye(A.shape[0]) - A, np.eye(A.shape[0]))
    T = {i: {} for i in present}
    for i in present:
        for j in present:
            blk = R[np.ix_(lo == j, lo == i)]
            T[i][j] = float(np.linalg.norm(blk, 'fro') / np.sqrt((lo == i).sum() * (lo == j).sum()))
    asym = sum(abs(T[a][b] - T[b][a]) for x, a in enumerate(present) for b in present[x + 1:])
    # RAW directed coupling asymmetry from the VAR coefficient A (rows=to, cols=from):
    # A[block j, block i] is the i->j coupling. Size-normalized off-diagonal blocks.
    def cn(j, i):
        blk = A[np.ix_(lo == j, lo == i)]
        return float(np.linalg.norm(blk, 'fro') / np.sqrt((lo == i).sum() * (lo == j).sum()))
    dir_asym = sum(abs(cn(b, a) - cn(a, b)) for x, a in enumerate(present) for b in present[x + 1:])
    net = {k: sum(cn(j, k) for j in present if j != k) - sum(cn(k, i) for i in present if i != k) for k in present}
    src_net = max(net, key=net.get)
    lam, u, w, _ = dominant_eigentriple(A)
    vl = {k: float(np.sum(np.abs(w[lo == k]) ** 2)) for k in present}
    vr = {k: float(np.sum(np.abs(u[lo == k]) ** 2)) for k in present}
    tl, tr = sum(vl.values()), sum(vr.values())
    vl = {k: vl[k] / tl for k in present}; vr = {k: vr[k] / tr for k in present}
    return dict(asym=asym, dir_asym=dir_asym, net=net, src_net=src_net, T=T,
                src_left=max(vl, key=vl.get), rec_right=max(vr, key=vr.get), vl=vl, vr=vr)

def surrogate_pvalue(G, lo, nsur=200, seed=0):
    """Null preserves each layer's own dynamics, destroys cross-layer direction."""
    rng = np.random.default_rng(seed)
    obs = transfer_and_source(fit_var(G), lo)["dir_asym"]
    null = np.empty(nsur)
    for b in range(nsur):
        Gs = G.copy()
        for k in LAYERS:
            cols = np.where(lo == k)[0]
            if len(cols):
                Gs[:, cols] = np.roll(G[:, cols], int(rng.integers(1, G.shape[0])), axis=0)
        null[b] = transfer_and_source(fit_var(Gs), lo)["dir_asym"]
    p = float((np.sum(null >= obs) + 1) / (nsur + 1))
    return dict(obs=float(obs), surr95=float(np.quantile(null, 0.95)), p=p, null_med=float(np.median(null)))

def leading_narrow_source(win, idx, tau=2.5, Kmax=6):
    info = pc_breadths(win, idx, Kmax)
    for d in info:
        if d["breadth"] <= tau:
            return LAYERS[int(np.argmax(d["layer"]))], float(d["layer"].max()), d["var"]
    return None, 0.0, 0.0

def analyze_window(win, idx, tau=2.5, r=2, nsur=200, seed=0):
    """Full CFP-LAR readout on one window."""
    U, purged, info = breadth_gated_purge(win, idx, tau)
    G, lo = layer_resid_factors(U, idx, r)
    A = fit_var(G)
    ts = transfer_and_source(A, lo)
    sur = surrogate_pvalue(G, lo, nsur=nsur, seed=seed)
    src_narrow, src_share, src_var = leading_narrow_source(win, idx, tau)
    broad_var = sum(d["var"] for d in purged)
    broad_rho = max([d["rho"] for d in purged], default=np.nan)
    return dict(purged=purged, broad_var=broad_var, broad_rho=broad_rho,
                asym=ts["asym"], dir_asym=ts["dir_asym"], net=ts["net"], src_net=ts["src_net"],
                asym_obs=sur["obs"], asym_surr95=sur["surr95"], asym_p=sur["p"],
                src_left=ts["src_left"], rec_right=ts["rec_right"], vl=ts["vl"], vr=ts["vr"],
                src_narrow=src_narrow, src_share=src_share, src_var=src_var,
                cross_sig=bool(sur["p"] < 0.05))

def classify(feat):
    """Decision tree on CFP-LAR features + data-level features.
    feat must also carry: jump_ratio, pca_jump, operator_quiet (bool)."""
    big_jump = feat.get("jump_ratio", 0) > 4.0 and feat.get("operator_quiet", False)
    pca_jumped = feat.get("pca_jump", 0) > 0.08
    if big_jump:
        return ("static_correlation", None) if pca_jumped else ("exogenous_jump", None)
    if pca_jumped and not feat["cross_sig"] and feat["broad_var"] < 0.05:
        return ("static_correlation", None)
    # significant directed cross-layer transmission -> cascade
    if feat["cross_sig"]:
        s = feat["src_narrow"] or feat["src_left"]
        if s == "C": return ("credit_to_equity", "C")
        if s == "V": return ("vol_to_equity", "V")
        if s == "E": return ("equity_feedback", "E")
        return ("mechanical_cascade", s)
    # no significant cross direction:
    broad_strong = feat["broad_var"] > 0.06 and (np.isnan(feat["broad_rho"]) or feat["broad_rho"] > 0.5)
    if broad_strong:
        return ("common_factor", None)
    # narrow single-layer mode with no cross transmission -> within-block feedback
    if feat["src_narrow"] is not None and feat["src_var"] > 0.045:
        return ("equity_feedback", "E") if feat["src_narrow"] == "E" else ("mechanical_cascade", feat["src_narrow"])
    return ("abstain", None)


# ---------- directional helpers (prewhitened lag-1) ----------
def ar1_innov(x):
    x = x - x.mean()
    if np.std(x) < 1e-9:
        return x
    rho = np.clip(np.corrcoef(x[:-1], x[1:])[0, 1], -0.999, 0.999)
    e = x[1:] - rho * x[:-1]
    return e / (np.std(e) + 1e-9)

def _layer_top_factor(U, idx, k):
    M = U[:, idx[k]]; M = M - M.mean(0)
    if M.shape[1] == 0:
        return np.zeros(U.shape[0])
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    return M @ vt[0]

def leads(eA, eB):
    """Directed lag-1 score: (A->B) - (B->A). Positive => A leads B."""
    n = min(len(eA), len(eB)); a = eA[:n]; b = eB[:n]
    return float(np.mean(a[:-1] * b[1:]) - np.mean(b[:-1] * a[1:]))

def source_combined(win, idx, tau=2.5):
    """Dimension-neutral source: leading narrow-PC pair + lag-1 direction.
    If a non-equity layer dominates the leading mode it is the source; if equity
    dominates, the strongest non-equity partner that LEADS equity is the source
    (else it is genuine equity feedback)."""
    U, purged, info = breadth_gated_purge(win, idx, tau)
    p = info[0]["layer"]; energy = {k: p[j] for j, k in enumerate(LAYERS)}
    a = max(energy, key=energy.get)
    facs = {k: ar1_innov(_layer_top_factor(U, idx, k)) for k in LAYERS}
    if a != "E":
        return a, energy, facs
    nonE = {k: energy[k] for k in LAYERS if k != "E"}
    b = max(nonE, key=nonE.get)
    if energy[b] > 0.10 and leads(facs[b], facs["E"]) > 0:
        return b, energy, facs
    return "E", energy, facs

def directionality(win, idx, tau=2.5):
    """Lag-1 directed score source->equity (Test C)."""
    src, energy, facs = source_combined(win, idx, tau)
    if src == "E":
        return src, 0.0
    return src, leads(facs[src], facs["E"])


def resid_rho_max(win, idx, tau=2.6):
    U, _, _ = breadth_gated_purge(win, idx, tau)
    r = 0.0
    for k in LAYERS:
        g = _layer_top_factor(U, idx, k)
        if np.std(g) > 1e-9:
            r = max(r, float(np.corrcoef(g[:-1], g[1:])[0, 1]))
    return r

# ---------- final CFP-LAR classifier ----------
def classify_cfp(win, idx, jump_ratio=0.0, pca_jump=0.0,
                 tau_broad=2.9, rho_destab=0.75):
    """Final CFP-LAR decision tree.
    Order: exogenous jump -> common factor (broad dominant mode) ->
    [destabilized?] -> directed cross-layer cascade (non-equity source) or equity feedback
    -> static correlation (covariance shock, operator quiet) -> abstain."""
    info = pc_breadths(win, idx, Kmax=6)
    lead_breadth = float(info[0]["breadth"])
    rho = resid_rho_max(win, idx, tau_broad)
    src, energy, facs = source_combined(win, idx, tau_broad)
    dir_score = 0.0 if src == "E" else leads(facs[src], facs["E"])
    feat = dict(lead_breadth=lead_breadth, src=src, dir_score=float(dir_score),
                resid_rho=float(rho), energy=energy)
    if jump_ratio > 4.0:
        feat["label"] = ("exogenous_jump", None); return feat
    if lead_breadth > tau_broad:
        feat["label"] = ("common_factor", None); return feat
    if rho > rho_destab:                       # a destabilizing mode is present
        if src in ("C", "V", "R"):
            feat["label"] = {"C": ("credit_to_equity", "C"),
                             "V": ("vol_to_equity", "V"),
                             "R": ("mechanical_cascade", "R")}[src]
        else:
            feat["label"] = ("equity_feedback", "E")
        return feat
    if pca_jump > 0.08:
        feat["label"] = ("static_correlation", None); return feat
    feat["label"] = ("abstain", None); return feat
