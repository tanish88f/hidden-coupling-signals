#!/usr/bin/env python3
"""Check 3+4+5+6 — orthogonality audit, incremental-prediction ladder,
cheap-baseline battle, and shift-nulls, on REAL data (2000-2021).

Ladder per target: M0 controls / M1 +SESL / M2 +ZFS / M3 both / M4 +interaction.
Walk-forward: expanding window, refit every 21d, purge = target horizon,
embargo = 5d. OOS starts 2005-01-01. Nulls: circular-shift of the SESL feature
(>=252d offset, 100 draws) preserving its autocorrelation while destroying
alignment; ΔR² of the real feature must sit in the right tail.
Outputs: results/ladder_results.csv, results/ladder_summary.md
"""
import numpy as np, pandas as pd, pathlib, json, sys

RES = pathlib.Path(__file__).resolve().parent.parent / "results"
rng = np.random.default_rng(7)
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"   # main | null0 | null1 | null2 | all

hc = pd.read_csv(RES / "hc_lite.csv.gz", index_col=0, parse_dates=True)
zf = pd.read_csv(RES / "zfs.csv.gz", index_col=0, parse_dates=True)
mk = pd.read_csv(RES / "market.csv.gz", index_col=0, parse_dates=True)

df = hc.join(zf, how="inner").join(mk, how="inner")
df["corrmom"] = df["avg_corr"] - df["avg_corr"].shift(21)
df["dvol"] = df["rvol"] - df["rvol"].shift(21)
df["fwd_dcorr21"] = df["avg_corr"].shift(-21) - df["avg_corr"]

# --- causal expanding residualization: HCperp = HC - E[HC | evt, rvol, corr]
X0 = df[["evt_only", "rvol", "avg_corr"]].values
y0 = df["HC"].values
hcp = np.full(len(df), np.nan)
idx_ok = np.isfinite(y0) & np.isfinite(X0).all(1)
for t0 in range(504, len(df), 21):
    m = idx_ok & (np.arange(len(df)) < t0)
    if m.sum() < 400: continue
    A = np.c_[np.ones(m.sum()), X0[m]]
    b, *_ = np.linalg.lstsq(A, y0[m], rcond=None)
    sl = slice(t0, min(t0 + 21, len(df)))
    hcp[sl] = y0[sl] - np.c_[np.ones(sl.stop - sl.start), X0[sl]] @ b
df["HCperp"] = hcp
df["dHC"] = df["HC"] - df["HC"].shift(21)

# --- orthogonality audit (Check 3)
audit = {}
sub = df[["HC", "HCperp", "evt_only", "rvol", "avg_corr", "vix",
          "beta1", "dbeta20", "slope", "curv"]].dropna()
audit["corr_HC_controls"] = sub[["HC", "evt_only", "rvol", "avg_corr", "vix"]].corr()["HC"].round(3).to_dict()
audit["corr_HCperp_controls"] = sub[["HCperp", "evt_only", "rvol", "avg_corr", "vix"]].corr()["HCperp"].round(3).to_dict()
audit["corr_HCperp_ZFS"] = sub[["HCperp", "beta1", "dbeta20", "slope", "curv"]].corr()["HCperp"].round(3).to_dict()
Xc = np.c_[np.ones(len(sub)), sub[["evt_only", "rvol", "avg_corr", "vix"]].values]
for zc in ["dbeta20", "slope"]:
    bz, *_ = np.linalg.lstsq(Xc, sub[zc].values, rcond=None)
    rz = sub[zc].values - Xc @ bz
    audit[f"corr_HCperp_{zc}_afterControls"] = round(float(np.corrcoef(sub["HCperp"], rz)[0, 1]), 3)

CTRL = ["evt_only", "rvol", "dvol", "avg_corr", "corrmom", "pca_conc",
        "vix", "dvix", "term", "dterm", "credit", "dcredit"]
SESL = ["HCperp", "dHC"]; ZFS = ["beta1", "dbeta20", "slope", "curv"]

def zsc(s):  # expanding z, causal
    m = s.expanding(252).mean().shift(1); sd = s.expanding(252).std().shift(1)
    return ((s - m) / sd).clip(-5, 5)

Z = pd.DataFrame({c: zsc(df[c]) for c in set(CTRL + SESL + ZFS)}, index=df.index)
Z["ix_hd"] = (Z["HCperp"] * Z["dbeta20"])
Z["ix_hs"] = (Z["HCperp"] * Z["slope"])

def walk_forward(y, cols, h, refit=21, start="2005-01-01", purge=None):
    purge = h if purge is None else purge
    X = Z[cols].values; yv = y.values
    n = len(y); ok = np.isfinite(yv) & np.isfinite(X).all(1)
    dates = y.index; oos_pred = np.full(n, np.nan)
    t_start = dates.searchsorted(pd.Timestamp(start))
    for t0 in range(t_start, n, refit):
        tr = ok & (np.arange(n) < t0 - purge - 5)
        if tr.sum() < 500: continue
        A = np.c_[np.ones(tr.sum()), X[tr]]
        b, *_ = np.linalg.lstsq(A, yv[tr], rcond=None)
        sl = slice(t0, min(t0 + refit, n))
        oos_pred[sl] = np.c_[np.ones(sl.stop - sl.start), X[sl]] @ b
    m = np.isfinite(oos_pred) & np.isfinite(yv)
    if m.sum() < 100: return np.nan, 0
    ss = 1 - np.nansum((yv[m] - oos_pred[m]) ** 2) / np.nansum((yv[m] - np.nanmean(yv[m])) ** 2)
    return ss, int(m.sum())

def hac_t(y, cols, key, lag=21):
    X = Z[cols]; m = y.notna() & X.notna().all(1)
    Xm = np.c_[np.ones(m.sum()), X[m].values]; ym = y[m].values
    b, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
    u = ym - Xm @ b; n, k = Xm.shape
    Sx = Xm.T @ Xm / n
    G = (Xm * u[:, None]).T @ (Xm * u[:, None]) / n
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1)
        Gl = (Xm[l:] * u[l:, None]).T @ (Xm[:-l] * u[:-l, None]) / n
        G += w * (Gl + Gl.T)
    V = np.linalg.pinv(Sx) @ G @ np.linalg.pinv(Sx) / n
    j = 1 + cols.index(key)
    return float(b[j] / np.sqrt(max(V[j, j], 1e-30)))

TARGETS = {"fwd_dcorr21": (df["fwd_dcorr21"], 21),
           "hedge_err20": (df["hedge_err20"], 20),
           "hedge_err60": (df["hedge_err60"], 60),
           "slope_chg20": (df["slope_chg20"], 20)}
MODELS = {"M0_ctrl": CTRL, "M1_sesl": CTRL + SESL, "M2_zfs": CTRL + ZFS,
          "M3_both": CTRL + SESL + ZFS, "M4_inter": CTRL + SESL + ZFS + ["ix_hd", "ix_hs"],
          "B_evt_only": ["evt_only"], "B_rvol_only": ["rvol"], "B_corr_only": ["avg_corr", "corrmom"]}

if MODE in ("main", "all"):
    rows = []
    for tname, (y, h) in TARGETS.items():
        for mname, cols in MODELS.items():
            r2, nobs = walk_forward(y, cols, h)
            rows.append({"target": tname, "model": mname, "oos_r2": r2, "n_oos": nobs})
    tab = pd.DataFrame(rows).pivot(index="target", columns="model", values="oos_r2").round(5)
    nob = pd.DataFrame(rows).pivot(index="target", columns="model", values="n_oos")

    # HAC t of key coeffs (pooled, diagnostic only)
    hacs = {}
    for tname, (y, h) in TARGETS.items():
        hacs[tname] = {"HCperp@M1": hac_t(y, CTRL + SESL, "HCperp"),
                       "dbeta20@M2": hac_t(y, CTRL + ZFS, "dbeta20"),
                       "slope@M2": hac_t(y, CTRL + ZFS, "slope"),
                       "ix_hd@M4": hac_t(y, CTRL + SESL + ZFS + ["ix_hd", "ix_hs"], "ix_hd"),
                       "ix_hs@M4": hac_t(y, CTRL + SESL + ZFS + ["ix_hd", "ix_hs"], "ix_hs")}
    tab.to_csv(RES / "ladder_results.csv")
    with open(RES / "ladder_main.json", "w") as f:
        json.dump({"audit": audit, "hac_t": hacs,
                   "n_oos": nob.to_dict()}, f, indent=1, default=str)
    print(tab)
    print("audit:", json.dumps(audit, indent=1, default=str)[:700])

# --- circular-shift nulls (100 draws) for the two headline targets
def shift_null(tname, base_cols, add_cols, feat, draws=100):
    y, h = TARGETS[tname]
    real_base, _ = walk_forward(y, base_cols, h, refit=63)
    real_full, _ = walk_forward(y, base_cols + add_cols, h, refit=63)
    real_gain = real_full - real_base
    gains = []
    orig = Z[feat].copy()
    for _ in range(draws):
        off = rng.integers(252, len(Z) - 252)
        for f in feat: Z[f] = np.roll(orig[f].values, off)
        Z["ix_hd"] = Z["HCperp"] * Z["dbeta20"]; Z["ix_hs"] = Z["HCperp"] * Z["slope"]
        g_full, _ = walk_forward(y, base_cols + add_cols, h, refit=63)
        g_base, _ = walk_forward(y, base_cols, h, refit=63)
        gains.append(g_full - g_base)
    for f in feat: Z[f] = orig[f]
    Z["ix_hd"] = Z["HCperp"] * Z["dbeta20"]; Z["ix_hs"] = Z["HCperp"] * Z["slope"]
    gains = np.array(gains)
    p = float((gains >= real_gain).mean())
    return {"real_gain": round(real_gain, 5), "null_mean": round(float(np.nanmean(gains)), 5),
            "null_p95": round(float(np.nanquantile(gains, 0.95)), 5), "p_value": round(p, 3)}

NULL_SPECS = {"null0": ("SESL_on_dcorr", "fwd_dcorr21", CTRL, SESL, ["HCperp", "dHC"]),
              "null1": ("SESL_on_hedgeerr", "hedge_err20", CTRL + ZFS, SESL, ["HCperp", "dHC"]),
              "null2": ("INTER_on_hedgeerr", "hedge_err20", CTRL + SESL + ZFS,
                        ["ix_hd", "ix_hs"], ["HCperp", "dHC"])}
if MODE in NULL_SPECS or MODE == "all":
    keys = [MODE] if MODE in NULL_SPECS else list(NULL_SPECS)
    nf = RES / "ladder_nulls.json"
    nulls = json.loads(nf.read_text()) if nf.exists() else {}
    for k in keys:
        name, tname, base, add, feat = NULL_SPECS[k]
        nulls[name] = shift_null(tname, base, add, feat)
        print(name, json.dumps(nulls[name]))
    nf.write_text(json.dumps(nulls, indent=1))
