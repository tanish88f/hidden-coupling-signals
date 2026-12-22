#!/usr/bin/env python3
"""Check 2b — HC-lite on REAL data (FF 30-industry daily returns, 1990-2021).
Resumable: run repeatedly until it prints DONE. See module docstring in git
history / memo for reductions vs full SESL (4 channels x 4 orders, knn graph,
observables = lambda2, giant share, spectral concentration, -mean d_L).
All constructions causal; includes a future-perturbation leakage assertion.
"""
import numpy as np, pandas as pd, pathlib
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

RES = pathlib.Path(__file__).resolve().parent.parent / "results"
CKPT = RES / "sesl_ckpt.npz"
W, ORDERS, NS, TAU, HMIN, KNN = 63, np.array([0, 4, 9, 19]), 8, 21, 252, 5

ret = pd.read_csv(RES / "ind_returns.csv.gz", index_col=0, parse_dates=True)
ret = ret.loc["1990-01-01":"2021-04-30"].dropna(how="all").ffill(limit=2).fillna(0.0)
T, N = ret.shape
r = ret.values.astype(np.float32)

if not CKPT.exists():
    # ---------- STAGE 1: drivers, order stack, symbols, controls ----------
    px = np.cumprod(1 + r.astype(np.float64), axis=0).astype(np.float32)
    neg = np.maximum(-r, 0); pos = np.maximum(r, 0)
    rs = pd.DataFrame(r).rolling(63).std().shift(1).values.astype(np.float32)
    vshock = np.abs(r) / np.where(rs > 1e-8, rs, np.nan)
    roll_max = pd.DataFrame(px).rolling(126, min_periods=20).max().values.astype(np.float32)
    dd = (roll_max - px) / roll_max
    chans = [neg, pos, vshock, dd]

    def stack(X):
        sw = sliding_window_view(X, W, axis=0)
        srt = np.sort(sw, axis=-1)[:, :, ::-1]
        E = np.full((T, N, len(ORDERS)), np.nan, np.float32)
        E[W - 1:] = srt[:, :, ORDERS]
        return E
    E = np.concatenate([stack(X) for X in chans], axis=2)
    NCH = E.shape[2]
    S = E.reshape(T, N * NCH)
    Q = np.full_like(S, np.nan)
    for t0 in range(HMIN, T, TAU):
        with np.errstate(all="ignore"):
            edges = np.nanquantile(S[:t0], np.arange(1, NS) / NS, axis=0)
        Q[t0:t0 + TAU] = (S[t0:t0 + TAU][None] > edges[:, None, :]).sum(0)
    Q[np.isnan(S)] = np.nan

    # leakage assertion (future perturbation cannot change past symbols)
    tchk = HMIN + 300
    S2 = S.copy(); S2[tchk + 1:] = S2[tchk + 1:] * 3 + 7
    Q2 = np.full_like(S2, np.nan)
    for t0 in range(HMIN, tchk + 1, TAU):
        e2 = np.nanquantile(S2[:t0], np.arange(1, NS) / NS, axis=0)
        Q2[t0:t0 + TAU] = (S2[t0:t0 + TAU][None] > e2[:, None, :]).sum(0)
    a, b = np.nan_to_num(Q2[HMIN:tchk - TAU]), np.nan_to_num(Q[HMIN:tchk - TAU])
    assert np.allclose(a, b), "LEAKAGE in quantizer"

    # controls: EVT-only (vectorized tail-excess mean), avg corr, pca, rvol
    k95 = max(1, int(round(0.05 * W)))
    swn = sliding_window_view(neg, W, axis=0)
    top = np.sort(swn, axis=-1)[:, :, -k95:].mean(-1).mean(1)
    evt = np.full(T, np.nan, np.float32); evt[W - 1:] = top
    avg_corr = np.full(T, np.nan, np.float32); pca = np.full(T, np.nan, np.float32)
    swr = sliding_window_view(r, 63, axis=0)
    for i in range(swr.shape[0]):
        C = np.corrcoef(swr[i])
        avg_corr[62 + i] = C[np.triu_indices(N, 1)].mean()
        ev = np.linalg.eigvalsh(np.nan_to_num(C)); pca[62 + i] = ev[-1] / ev.sum()
    rvol = pd.Series((r ** 2).mean(1), index=ret.index).rolling(21).mean().pipe(np.sqrt).values * np.sqrt(252)
    np.savez_compressed(CKPT, q=Q.reshape(T, N, NCH), evt=evt, avg_corr=avg_corr,
                        pca=pca, rvol=rvol, t_done=HMIN,
                        lam2=np.full(T, np.nan), giant=np.full(T, np.nan),
                        spec=np.full(T, np.nan), mdl=np.full(T, np.nan))
    print(f"STAGE1 done (T={T}, N={N}, sym={NCH}); rerun for stage 2")
    raise SystemExit

ck = dict(np.load(CKPT))
q = ck["q"]; t_done = int(ck["t_done"]); NCH = q.shape[2]
lam2, giant, spec, mdl = ck["lam2"], ck["giant"], ck["spec"], ck["mdl"]
if t_done < T:
    # ---------- STAGE 2: daily graph observables (chunked) ----------
    import time
    I = np.eye(N, dtype=np.float32); t = t_done; t_end = T; start = time.time()
    iu = np.triu_indices(N, 1)
    while t < t_end and time.time() - start < 30:
        x = q[t]; valid = ~np.isnan(x)
        if valid.sum() >= N * NCH * 0.5:
            xa = np.nan_to_num(x); va = valid.astype(np.float32)
            diff = np.abs(xa[:, None, :] - xa[None, :, :])
            both = va[:, None, :] * va[None, :, :]
            cnt = both.sum(-1); cnt[cnt == 0] = 1
            D = (diff * both).sum(-1) / cnt * NCH
            mdl[t] = D[iu].mean()
            med = np.median(D[iu]) or 1.0
            Wsim = np.exp(-(D / med) ** 2); np.fill_diagonal(Wsim, 0)
            nn = np.argsort(D + I * 1e9, axis=1)[:, :KNN]
            A = np.zeros((N, N), np.float32)
            rows = np.repeat(np.arange(N), KNN); A[rows, nn.ravel()] = Wsim[rows, nn.ravel()]
            A = np.maximum(A, A.T)
            deg = A.sum(1); dinv = 1 / np.sqrt(np.where(deg > 1e-12, deg, 1))
            Ln = I - (A * dinv[:, None]) * dinv[None, :]
            lam2[t] = np.linalg.eigvalsh(Ln)[1]
            lev = np.sort(np.linalg.eigvalsh(np.diag(deg) - A))[::-1]
            spec[t] = lev[:3].sum() / max(lev.sum(), 1e-12)
            _, lab = connected_components(csr_matrix(A > 0), directed=False)
            giant[t] = np.bincount(lab).max() / N
        t += 1
    ck.update(t_done=t, lam2=lam2, giant=giant, spec=spec, mdl=mdl)
    np.savez_compressed(CKPT, **ck)
    print(f"STAGE2 progress: {t}/{T}")
    if t < T:
        raise SystemExit

# ---------- STAGE 3: composites ----------
idx = ret.index
def zexp(a, mh=252):
    s = pd.Series(a, index=idx)
    m = s.expanding(mh).mean().shift(1); sd = s.expanding(mh).std().shift(1)
    return (s - m) / sd

HC = (zexp(lam2) + zexp(giant) + zexp(spec) + zexp(-mdl)) / 4
VC = (zexp(ck["avg_corr"]) + zexp(ck["pca"]) + zexp(ck["rvol"])) / 3
out = pd.DataFrame({"HC": HC, "VC": VC, "LCA": HC - VC, "avg_corr": ck["avg_corr"],
                    "pca_conc": ck["pca"], "rvol": ck["rvol"], "evt_only": ck["evt"],
                    "lam2": lam2, "giant": giant, "spec": spec, "mean_dL": mdl}, index=idx)
out.to_csv(RES / "hc_lite.csv.gz", float_format="%.6f")
c = out[["HC", "avg_corr", "rvol", "evt_only"]].dropna().corr()["HC"].round(3)
print("DONE hc_lite:", out.dropna().shape, "| corr(HC, avg_corr/rvol/evt):",
      c["avg_corr"], c["rvol"], c["evt_only"])
