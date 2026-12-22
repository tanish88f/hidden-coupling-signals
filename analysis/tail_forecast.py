"""Does the tail-state signal help forecast how correlated 30 industries will be, beyond simple statistics?

Every forecast uses only earlier data: an expanding regression refitted every 63 days, with the last 26 days left out.
The July 2026 study stopped in April 2021, so later days are a fresh test.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import tail_state  # noqa: E402
from public_data import industries, markets  # noqa: E402

GAP, REFIT, START, FRESH = 26, 63, "2005-01-01", "2021-05-01"
CONTROLS = ["tail_size", "volatility", "volatility_change", "correlation", "correlation_change", "first_factor",
            "vix", "d_vix", "term", "d_term", "credit", "d_credit"]
SIGNAL = ["signal_left", "signal_change"]
TARGETS = {"change_ahead": "change in 63-day correlation", "next_correlation": "correlation over the next 21 days"}


def leftover(y, x, first=504, refit=21):
    """The part of y that x does not explain, with coefficients from earlier days only."""
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    design, out = np.c_[np.ones(len(y)), x], np.full(len(y), np.nan)
    for t in range(first, len(y), refit):
        past = ok[:t]
        if past.sum() >= 400:
            b = np.linalg.lstsq(design[:t][past], y[:t][past], rcond=None)[0]
            out[t:t + refit] = y[t:t + refit] - design[t:t + refit] @ b
    return out


def build(first="1990"):
    path = ROOT / "results" / "tail_features.csv"
    if path.exists():
        f = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        f = tail_state.features(industries())
        f.to_csv(path, float_format="%.8g")
    d = f.join(markets()).loc[first:]
    d["volatility_change"] = d.volatility - d.volatility.shift(21)
    d["correlation_change"] = d.correlation - d.correlation.shift(21)
    d["signal_left"] = leftover(d.signal.to_numpy(), d[["tail_size", "volatility", "correlation"]].to_numpy())
    d["signal_change"] = d.signal - d.signal.shift(21)
    return d, d[CONTROLS + SIGNAL].apply(tail_state.expanding_z).clip(-5, 5)


def forecast(y, x, days):
    """Out-of-sample forecasts for the positions in days."""
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    a = np.c_[np.ones(len(y)), np.where(np.isfinite(x), x, 0)] * ok[:, None]
    v = np.where(ok, y, 0)
    out = np.full(len(y), np.nan)
    xx, xy, done = np.zeros((a.shape[1],) * 2), np.zeros(a.shape[1]), 0
    for t in range(days[0], days[-1] + 1, REFIT):
        new = a[done:t - GAP]
        xx, xy, done = xx + new.T @ new, xy + new.T @ v[done:t - GAP], t - GAP
        out[t:t + REFIT] = a[t:t + REFIT] @ np.linalg.lstsq(xx, xy, rcond=None)[0]
    return out


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def study(first="1990", shifts=1000, planted=0, seed=20261222):
    """Compare simple statistics with and without the signal, against copies of the signal moved in time."""
    rng = np.random.default_rng(seed)
    d, z = build(first)
    both = z.to_numpy()
    base, signal = both[:, :len(CONTROLS)], both[:, len(CONTROLS):]
    ready = np.isfinite(both).all(1)
    begin, out = np.flatnonzero(ready)[0], {}

    def moved():
        return np.vstack([signal[:begin], np.roll(signal[begin:], rng.integers(252, len(z) - begin - 252), axis=0)])

    for name in TARGETS:
        y = np.where(ready, d[name], np.nan)
        days = np.flatnonzero(np.isfinite(y) & (d.index >= START))
        periods = {"to April 2021": d.index[days] < FRESH, "from May 2021": d.index[days] >= FRESH,
                   "all days": np.ones(len(days), bool)}
        simple = forecast(y, base, days)[days]

        def gains(extra):
            p = forecast(y, np.c_[base, extra], days)[days]
            return [r2(y[days][k], p[k]) - r2(y[days][k], simple[k]) for k in periods.values()]
        real, null = np.array(gains(signal)), np.array([gains(moved()) for _ in range(shifts)])
        out[name] = {k: {"days": int(m.sum()), "simple": r2(y[days][m], simple[m]), "gain": real[i],
                         "moved_median": float(np.median(null[:, i])), "moved_5th": float(np.quantile(null[:, i], 0.05)),
                         "moved_95th": float(np.quantile(null[:, i], 0.95)),
                         "p": float((1 + np.sum(null[:, i] >= real[i])) / (shifts + 1))} for i, (k, m) in enumerate(periods.items())}
        if planted:
            unknown = np.full(len(y), np.nan)
            unknown[days] = (y[days] - simple) / np.std(y[days] - simple)
            fitted = forecast(y, base, np.arange(begin + 1000, days[0]))
            early = slice(begin + 1000, days[0])
            unknown[early] = (y[early] - fitted[early]) / np.nanstd(y[early] - fitted[early])
            power = []
            for share in (0.01, 0.02, 0.05, 0.10):
                g = []
                for _ in range(planted):
                    extra = moved()
                    x = np.sqrt(share) * unknown + np.sqrt(1 - share) * extra[:, 0]
                    extra[:, 0] = np.where(np.isfinite(x), x, extra[:, 0])
                    g.append(gains(extra)[2])
                power.append({"share": share, "median_gain": float(np.median(g)),
                              "found": float(np.mean(np.array(g) > np.quantile(null[:, 2], 0.95)))})
            out[name]["planted"] = power
    return out | {"last_day": str(d.index[-1].date()), "first_day_used": str(d.index[begin].date())}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    result = {"history from 1990": study("1990", n, n // 5), "history from 2000": study("2000", n)}
    (ROOT / "results" / "tail_forecast.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
