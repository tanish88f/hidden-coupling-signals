"""The tail-state signal: how similar are the recent extremes of a set of return series?

Each series is described by its largest losses, gains, volatility-scaled moves and drawdowns over the last 63 days. The
values are turned into eight levels with cutoffs from earlier data only. Series with similar states are joined in a
graph, and the signal is high when that graph is tightly connected.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

WINDOW, RANKS, LEVELS, REFIT, WARMUP, NEIGHBOURS = 63, [0, 4, 9, 19], 8, 21, 252, 5


def expanding_z(s, warmup=WARMUP):
    """Standardize with the mean and standard deviation of earlier days only."""
    return (s - s.expanding(warmup).mean().shift(1)) / s.expanding(warmup).std().shift(1)


def states(returns):
    """Integer state of every series on every day: array of shape (days, series, 16)."""
    r = returns.to_numpy(np.float32)
    price = np.cumprod(1 + r.astype(float), axis=0)
    vol = returns.rolling(63).std().shift(1).to_numpy()
    peak = pd.DataFrame(price).rolling(126, min_periods=20).max().to_numpy()
    channels = [np.maximum(-r, 0), np.maximum(r, 0), np.abs(r) / np.where(vol > 1e-8, vol, np.nan), 1 - price / peak]
    values = []
    for x in channels:
        ordered = np.sort(sliding_window_view(x.astype(np.float32), WINDOW, axis=0), axis=-1)[:, :, ::-1]
        values.append(np.concatenate([np.full((WINDOW - 1, r.shape[1], len(RANKS)), np.nan), ordered[:, :, RANKS]]))
    values = np.concatenate(values, axis=2)
    out = np.full_like(values, np.nan)
    for start in range(WARMUP, len(r), REFIT):
        with np.errstate(all="ignore"):
            cuts = np.nanquantile(values[:start], np.arange(1, LEVELS) / LEVELS, axis=0)
        block = values[start:start + REFIT]
        out[start:start + REFIT] = np.where(np.isnan(block), np.nan, (block[None] > cuts[:, None]).sum(0))
    return out


def graph_features(state):
    """Connectivity, size of the largest cluster, spectral concentration and mean distance for one day."""
    n = len(state)
    known = ~np.isnan(state)
    if known.sum() < known.size / 2:
        return [np.nan] * 4
    s, k = np.nan_to_num(state), known.astype(float)
    shared = np.maximum((k[:, None] * k[None]).sum(-1), 1)
    dist = (np.abs(s[:, None] - s[None]) * k[:, None] * k[None]).sum(-1) / shared * state.shape[1]
    upper = dist[np.triu_indices(n, 1)]
    weight = np.exp(-(dist / (np.median(upper) or 1.0)) ** 2)
    np.fill_diagonal(weight, 0)
    near = np.argsort(dist + np.eye(n) * 1e9, axis=1)[:, :NEIGHBOURS]
    adj = np.zeros((n, n))
    rows = np.repeat(np.arange(n), NEIGHBOURS)
    adj[rows, near.ravel()] = weight[rows, near.ravel()]
    adj = np.maximum(adj, adj.T)
    degree = adj.sum(1)
    scale = 1 / np.sqrt(np.where(degree > 1e-12, degree, 1))
    connectivity = np.linalg.eigvalsh(np.eye(n) - adj * scale[:, None] * scale)[1]
    spectrum = np.linalg.eigvalsh(np.diag(degree) - adj)[::-1]
    cluster = np.bincount(connected_components(csr_matrix(adj > 0), directed=False)[1]).max() / n
    return [connectivity, cluster, spectrum[:3].sum() / max(spectrum.sum(), 1e-12), upper.mean()]


def features(returns):
    """The signal and the simple statistics it has to beat, one row per day."""
    r = returns.to_numpy()
    g = pd.DataFrame([graph_features(s) for s in states(returns)], index=returns.index,
                     columns=["connectivity", "cluster", "concentration", "distance"])
    out = pd.DataFrame(index=returns.index)
    out["signal"] = (expanding_z(g.connectivity) + expanding_z(g.concentration) + expanding_z(-g.distance)) / 3
    out["cluster"] = g.cluster
    losses = np.sort(sliding_window_view(np.maximum(-r, 0), WINDOW, axis=0), axis=-1)
    out["tail_size"] = np.r_[np.full(WINDOW - 1, np.nan), losses[:, :, -3:].mean((1, 2))]
    corr = [np.corrcoef(w) for w in sliding_window_view(r, WINDOW, axis=0)]
    upper = np.triu_indices(r.shape[1], 1)
    out["correlation"] = np.r_[np.full(WINDOW - 1, np.nan), [c[upper].mean() for c in corr]]
    out["first_factor"] = np.r_[np.full(WINDOW - 1, np.nan), [np.linalg.eigvalsh(c)[-1] / len(c) for c in corr]]
    out["volatility"] = np.sqrt((returns ** 2).mean(axis=1).rolling(21).mean() * 252)
    ahead = np.array([np.corrcoef(w)[upper].mean() for w in sliding_window_view(r, 21, axis=0)])
    out["next_correlation"] = pd.Series(np.r_[np.full(20, np.nan), ahead], index=returns.index).shift(-21)
    out["change_ahead"] = out.correlation.shift(-21) - out.correlation
    return out
