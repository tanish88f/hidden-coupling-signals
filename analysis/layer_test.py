"""Can the layered-pressure detector name the market where stress starts?

It runs the unchanged detector in layers/ on real markets, on the same returns with the days shuffled, and on simulated
markets with a planted source.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "layers")]
import cfp_estimator as estimator  # noqa: E402
import cfp_robust as detector  # noqa: E402

WINDOW, HISTORY = 200, 252
MARKETS = "ECRV"
SOURCES = ("credit_to_equity", "vol_to_equity", "mechanical_cascade", "multi_source")
CALM = {"Calm 2013-14": ("2013-06-01", "2014-12-31"), "Calm 2017": ("2017-01-01", "2017-12-31")}
EVENTS = {"Global financial crisis": ("2007-06-01", "2009-06-30"), "Flash crash": ("2010-03-01", "2010-06-30"),
          "Euro crisis, U.S. downgrade": ("2011-05-01", "2011-12-31"), "China devaluation": ("2015-06-01", "2015-10-31"),
          "January 2016": ("2015-12-01", "2016-03-31"), "Volatility spike 2018": ("2017-12-01", "2018-03-31"),
          "Late 2018": ("2018-09-01", "2019-01-31"), "Covid": ("2019-12-01", "2020-05-31"),
          "Rate rises 2022": ("2021-11-01", "2022-12-31"), "Bank failures 2023": ("2023-01-01", "2023-06-30")}


def load():
    path = ROOT / "data" / "prices" / "panel.csv"
    if not path.exists():
        raise SystemExit("No data. Run: python data/fetch_prices.py --out data/prices  (see data/README.md)")
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def state(returns):
    """Price levels (up to a constant), each standardized with its own last 252 days."""
    level = returns.cumsum()
    level["C_spread"] = level["C_LQD"] - level["C_HYG"]
    roll = level.rolling(HISTORY, min_periods=HISTORY // 2)
    z = (level - roll.mean()) / roll.std()
    return z, {k: np.flatnonzero([c[0] == k for c in z]) for k in MARKETS}


def moves(w):
    size = np.linalg.norm(np.diff(w, axis=0), axis=1)

    def share(x):
        e = np.linalg.eigvalsh(np.cov(np.diff(x, axis=0).T))
        return e[-1] / e.sum()
    return size.max() / np.median(size), share(w[len(w) // 2:]) - share(w[:len(w) // 2])


def measure(w, idx):
    left, _, info = estimator.breadth_gated_purge(w, idx, 2.9)
    f = {k: estimator._layer_top_factor(left, idx, k) for k in idx}
    rho = {k: float(np.corrcoef(f[k][:-1], f[k][1:])[0, 1]) for k in idx}
    lead = max("CRV", key=rho.get)
    return {"jump": moves(w)[0], "common": detector._common_innov_score(f), "breadth": info[0]["breadth"],
            "persistence": rho[lead], "gap": rho[lead] - max(v for k, v in rho.items() if k != lead),
            **{f"rho_{k}": v for k, v in rho.items()}}


def windows(returns, step, start=None, end=None):
    z, idx = state(returns)
    a = z.to_numpy()
    for e in range(HISTORY // 2 + WINDOW, len(a), step):
        if (start is None or z.index[e] >= pd.Timestamp(start)) and (end is None or z.index[e] <= pd.Timestamp(end)):
            w = a[e - WINDOW + 1:e + 1]
            if np.isfinite(w).all():
                yield z.index[e], w, idx


def label(w, idx, seed):
    jump, share = moves(w)
    return detector.classify_robust(w, idx, jump_ratio=jump, pca_jump=share, nboot=12, seed=seed)["label"]


def shuffled(returns, rng):
    """The same days in random order: same-day links stay, everything that builds up over time is gone."""
    return pd.DataFrame(returns.to_numpy()[rng.permutation(len(returns))], returns.index, returns.columns)


def simulated(base, source, rng, sizes=(13, 5, 4, 4)):
    """Four independent markets that revert at rate base. If source is given, credit reverts at that rate instead."""
    cols, idx, start = [], {}, 0
    for k, n in zip(MARKETS, sizes):
        phi = source if source and k == "C" else base
        e = rng.standard_normal((WINDOW + 300, n + 1)) * np.sqrt(1 - phi ** 2)
        x = np.zeros_like(e)
        for t in range(1, len(e)):
            x[t] = phi * x[t - 1] + e[t]
        cols.append(x[300:, :1] + 0.7 * x[300:, 1:])
        idx[k] = np.arange(start, start + n)
        start += n
    return np.hstack(cols), idx


def main(shuffles=200, samples=200):
    rng = np.random.default_rng(20261222)
    returns, out, rows = load(), {}, []
    for name, (a, b) in {**CALM, **EVENTS}.items():
        for day, w, idx in windows(returns, 5, a, b):
            rows.append({"period": name, "date": day.date(), "label": label(w, idx, int(day.value % 100000)), **measure(w, idx)})
    real = pd.DataFrame(rows)
    real.to_csv(ROOT / "results" / "layer_windows.csv", index=False, float_format="%.4f")
    event = real[real.period.isin(EVENTS)]
    names = real[real.label.isin(SOURCES)]
    out["real"] = {"event_windows": len(event), "calm_windows": len(real) - len(event), "named_a_source": len(names),
                   "labels": {k: g.label.value_counts().to_dict() for k, g in real.groupby("period", sort=False)}}

    calm = real[real.period == "Calm 2013-14"]
    limit = {"common": calm.common.quantile(0.1), "persistence": calm.persistence.quantile(0.9),
             "gap": calm.gap.quantile(0.95), "jump": calm.jump.quantile(0.95)}

    def fires(d):
        return ((d.common <= limit["common"]) & (d.persistence >= limit["persistence"]) & (d.gap >= limit["gap"])
                & (d.jump <= limit["jump"]) & (d.breadth < 2.9))
    out["second_rule"] = {"limits": limit, "events_fired": int(fires(event).sum()),
                          "gap_exceeded": float((event.gap >= limit["gap"]).mean())}

    named = [label(w, i, n) in SOURCES for n in range(shuffles // 4) for _, w, i in windows(shuffled(returns, rng), 250)]
    out["shuffled_named_a_source"] = {"windows": len(named), "share": float(np.mean(named))}
    null = pd.DataFrame([measure(w, i) for _ in range(shuffles) for _, w, i in windows(shuffled(returns, rng), 100)])
    rho = [f"rho_{k}" for k in MARKETS]
    whole = pd.DataFrame([measure(w, i) for _, w, i in windows(returns, 20)])
    out["persistence"] = {
        n: {"median": {k: float(d[f"rho_{k}"].median()) for k in MARKETS}, "above_0.75": float((d[rho] > 0.75).to_numpy().mean()),
            "all_above_0.75": float((d[rho] > 0.75).all(axis=1).mean()),
            "gap_quantiles": d.gap.quantile([0.05, 0.5, 0.95, 0.99]).to_list(), "gap_exceeded": float((d.gap >= limit["gap"]).mean()),
            "second_rule_fires": float(fires(d).mean()), "windows": len(d)}
        for n, d in {"all days": whole, "events": event, "shuffled": null}.items()}

    planted = []
    for base in (0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        for source in (0.97, None):
            hit = [label(*simulated(base, source, rng), seed=s) for s in range(samples)]
            planted.append({"base": base, "planted": bool(source), "credit_named": hit.count("credit_to_equity") / samples,
                            "any_source": sum(h in SOURCES for h in hit) / samples})
    out["planted"] = planted
    (ROOT / "results" / "layer_test.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(*map(int, sys.argv[1:])), indent=1, default=float))
