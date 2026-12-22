"""
LCP Phase 2A — core blocked-resolvent operator analysis engine.

All operator quantities are computed from a generator matrix B (n x n) and a
dict of layer index-slices. The same function is used for ORACLE (true B_t,
which we construct) and ESTIMATED (B_hat from finite data) passes.

Conventions (matching Phase 1B):
  margin  m   = -lambda_max( sym B ),   sym B = (B + B^T)/2     (the "clock")
  resolvent   R(z) = (zI - B)^{-1}
  Schur margin (layer k): m_k_tilde = -lambda_max( sym S_k ),
       S_k = B_kk - B_k.kbar (B_kbar.kbar)^{-1} B_kbar.k   (z0 = 0, regularized)
  dominant eigentriple of B: lambda_1 (largest real part), right u1, left w1,
       normalized w1^* u1 = 1
  visibility (right-eig / response geometry):  Vr_k = ||P_k u1||^2
  co-visibility (left-eig / receptivity):      Vl_k = ||P_k w1||^2
  residue transfer (drop common 1/|z-lambda1|): Tres_{i->j} ~ ||P_j u1|| * ||P_i w1||
  full-resolvent transfer at z:  Tfull_{i->j}(z) = || P_j R(z) P_i ||_2
  non-normality: eigenvalue condition number kappa1 = ||u1||*||w1|| (w1^*u1=1, >=1),
       Henrici departure-from-normality, transfer asymmetry.
"""
import numpy as np
from scipy import linalg as sla

LAYERS = ["E", "C", "R", "V"]

def make_layers(dE=50, dC=15, dR=5, dV=8):
    dims = {"E": dE, "C": dC, "R": dR, "V": dV}
    idx, start = {}, 0
    for k in LAYERS:
        idx[k] = np.arange(start, start + dims[k]); start += dims[k]
    return dims, idx, start  # start == n

def block(B, idx, i, j):
    return B[np.ix_(idx[i], idx[j])]

def sym(M):
    return 0.5 * (M + M.T)

def margin(M):
    # -lambda_max(sym M)
    return -np.max(np.linalg.eigvalsh(sym(M)))

def schur_margin(B, idx, k, eta=1e-6):
    """Effective (Schur) margin of layer k after eliminating the rest (z0=0).
    S_k = B_kk - B_k,kbar (B_kbar,kbar)^{-1} B_kbar,k, regularized inverse."""
    other = [l for l in idx if l != k]
    ik = idx[k]
    ib = np.concatenate([idx[l] for l in other])
    Bkk = B[np.ix_(ik, ik)]
    Bko = B[np.ix_(ik, ib)]
    Bok = B[np.ix_(ib, ik)]
    Boo = B[np.ix_(ib, ib)]
    # regularized solve for (Boo)^{-1} Bok  -> shift away from singular
    # use (Boo - eta*I)^{-1} via solve; if Boo near-singular, ridge stabilizes
    try:
        M = Boo - eta * np.eye(Boo.shape[0])
        X = np.linalg.solve(M, Bok)
    except np.linalg.LinAlgError:
        X = np.linalg.pinv(Boo, rcond=1e-8) @ Bok
    Sk = Bkk - Bko @ X
    return -np.max(np.linalg.eigvalsh(sym(Sk))), Sk

def dominant_eigentriple(B):
    """Return lambda1 (largest real part), right u1, left w1 with w1^* u1 = 1."""
    w, vl, vr = sla.eig(B, left=True, right=True)
    i = int(np.argmax(w.real))
    lam = w[i]
    u1 = vr[:, i]
    w1 = vl[:, i]
    # normalize so that w1^* u1 = 1
    denom = np.vdot(w1, u1)  # conj(w1) . u1
    if abs(denom) < 1e-14:
        # near-defective; fall back to a tiny regularization
        denom = denom + 1e-14
    w1 = w1 / np.conj(denom)
    # also normalize u1 to unit length for visibility (||u1||=1), then carry the
    # biorthogonal scale on w1 so that w1^* u1 stays = 1
    nu = np.linalg.norm(u1)
    u1 = u1 / nu
    w1 = w1 * nu
    return lam, u1, w1, w

def proj_energy(vec, idx, k):
    """||P_k vec||^2 for (possibly complex) vec, vec assumed unit or not."""
    v = vec[idx[k]]
    return float(np.vdot(v, v).real)

def layer_participations(u1, w1, idx):
    """Right (Vr), left (Vl) per-layer energy of the dominant mode (normalized)."""
    nu = float(np.vdot(u1, u1).real)
    nw = float(np.vdot(w1, w1).real)
    Vr = {k: proj_energy(u1, idx, k) / nu for k in idx}
    Vl = {k: proj_energy(w1, idx, k) / nw for k in idx}
    return Vr, Vl

def residue_transfer(Vr, Vl, idx):
    """Tres_{i->j} ~ sqrt(Vr_j * Vl_i) (common 1/|z-lambda1| dropped).
    Returns matrix T[i][j] (from i to j) and asymmetry A[i][j]=T_{i->j}-T_{j->i}."""
    ks = list(idx.keys())
    T = {i: {} for i in ks}
    for i in ks:
        for j in ks:
            T[i][j] = np.sqrt(max(Vr[j], 0) * max(Vl[i], 0))
    A = {i: {j: T[i][j] - T[j][i] for j in ks} for i in ks}
    return T, A

def full_resolvent_transfer(B, idx, z):
    """Tfull_{i->j}(z) = ||P_j (zI-B)^{-1} P_i||_2 via spectral norm of the block."""
    n = B.shape[0]
    R = np.linalg.solve(z * np.eye(n) - B, np.eye(n))
    ks = list(idx.keys())
    T = {i: {} for i in ks}
    for i in ks:
        for j in ks:
            blk = R[np.ix_(idx[j], idx[i])]
            T[i][j] = float(np.linalg.norm(blk, 2))
    return T

def departure_from_normality(B):
    """Henrici's departure from normality: sqrt(||B||_F^2 - sum |lambda_i|^2)."""
    w = np.linalg.eigvals(B)
    fro2 = np.linalg.norm(B, 'fro') ** 2
    return float(np.sqrt(max(fro2 - np.sum(np.abs(w) ** 2), 0.0)))

def kappa1(u1, w1):
    """Eigenvalue condition number of dominant mode: ||u1||*||w1|| with w1^*u1=1."""
    # we normalized ||u1||=1 and scaled w1 so w1^*u1=1; recompute robustly
    return float(np.linalg.norm(u1) * np.linalg.norm(w1) / max(abs(np.vdot(w1, u1)), 1e-14))

def analyze(B, idx, z_dc=0.0):
    """Full operator readout from a single generator B."""
    out = {}
    out["m_full"] = margin(B)
    out["m_naive"] = {k: margin(block(B, idx, k, k)) for k in idx}
    sm = {}
    for k in idx:
        sm[k] = schur_margin(B, idx, k)[0]
    out["m_schur"] = sm
    lam, u1, w1, spec = dominant_eigentriple(B)
    out["lambda1"] = lam
    out["spec"] = spec
    Vr, Vl = layer_participations(u1, w1, idx)
    out["Vr"], out["Vl"] = Vr, Vl
    out["u1"], out["w1"] = u1, w1
    Tres, Ares = residue_transfer(Vr, Vl, idx)
    out["Tres"], out["Ares"] = Tres, Ares
    out["kappa1"] = kappa1(u1, w1)
    out["dep_normal"] = departure_from_normality(B)
    # scalar asymmetry energy across layer pairs
    ks = list(idx.keys())
    asym = 0.0
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            asym += abs(Ares[ks[a]][ks[b]])
    out["asym_total"] = asym
    # DC-gain full transfer (z slightly off 0 to stay regular; B stable so 0 ok)
    try:
        out["Tfull_dc"] = full_resolvent_transfer(B, idx, z_dc + 0j)
    except Exception:
        out["Tfull_dc"] = None
    return out


def _safe_shift(B):
    """Pick real s so (sI - B) is comfortably invertible (right of spectrum)."""
    try:
        mr = float(np.max(np.linalg.eigvals(B).real))
    except Exception:
        mr = 0.0
    return max(0.25, mr + 0.15)

def resolvent_transfer(B, idx, s=None):
    """Robust cross-layer transfer via averaged resolvent BLOCK norms.
    Tfull[i][j] = ||P_j (sI-B)^{-1} P_i||_F / sqrt(d_i d_j)  (size-normalized).
    Returns T, asym_total (cross-layer), and net-export source ranking."""
    if s is None: s = _safe_shift(B)
    n = B.shape[0]
    R = np.linalg.solve(s*np.eye(n) - B, np.eye(n))
    ks = list(idx.keys())
    T = {i:{} for i in ks}
    for i in ks:
        for j in ks:
            blk = R[np.ix_(idx[j], idx[i])]
            T[i][j] = float(np.linalg.norm(blk, 'fro') / np.sqrt(len(idx[i])*len(idx[j])))
    asym = 0.0
    for a in range(len(ks)):
        for b in range(a+1, len(ks)):
            asym += abs(T[ks[a]][ks[b]] - T[ks[b]][ks[a]])
    # net export per layer (outgoing - incoming), cross-layer only
    net = {}
    for k in ks:
        out_ = sum(T[k][j] for j in ks if j != k)
        in_  = sum(T[i][k] for i in ks if i != k)
        net[k] = out_ - in_
    return T, asym, net
