"""What can a limit of 0.75 on persistence tell apart?

1. Random walks: how often the lag-one correlation of a window is 0.75 or less, for the walk itself and for the walk
   standardized with its trailing 252 days, as the detector does. Writes results/random_walks.json.
2. A planted source: the detector in layers/ against the plain rule "name the most persistent of credit, rates and
   volatility", on the same simulated windows. Writes results/planted_source.json (a few minutes).

Run: python analysis/persistence_check.py            part 1
     python analysis/persistence_check.py --planted  part 2
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "analysis")]
import layer_test  # noqa: E402

LIMIT, HISTORY = 0.75, layer_test.HISTORY
OTHERS = (0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def lag_one(x):
    """For each row: the lag-one correlation r, and q = size of the daily changes over size of the series (both centred)."""
    u = x[:, :-1] - x[:, :-1].mean(1, keepdims=True)
    v = x[:, 1:] - x[:, 1:].mean(1, keepdims=True)
    uu, vv = (u * u).sum(1), (v * v).sum(1)
    return (u * v).sum(1) / np.sqrt(uu * vv), np.sqrt(((v - u) ** 2).sum(1) / uu)


def standardize(level, history=HISTORY):
    """Subtract the trailing mean and divide by the trailing standard deviation, as layer_test.state does."""
    one = np.cumsum(np.pad(level, ((0, 0), (1, 0))), axis=1)
    two = np.cumsum(np.pad(level ** 2, ((0, 0), (1, 0))), axis=1)
    mean = (one[:, history:] - one[:, :-history]) / history
    var = (two[:, history:] - two[:, :-history] - history * mean ** 2) / (history - 1)
    return (level[:, history - 1:] - mean) / np.sqrt(var)


def walk_sample(window, series, samples, rng):
    """r and q for `samples` windows of `window` days of a random walk, raw or standardized."""
    r, q = [], []
    for start in range(0, samples, 10_000):
        n = min(10_000, samples - start)
        if series == "walk":
            x = rng.standard_normal((n, window)).cumsum(1)
        else:
            x = standardize(rng.standard_normal((n, window + HISTORY - 1)).cumsum(1))
        a, b = lag_one(x)
        r.append(a)
        q.append(b)
    return np.concatenate(r), np.concatenate(q)


def random_walks(windows=(50, 100, 200, 500), samples=100_000):
    out = []
    for window in windows:
        for series, n in (("walk", samples), ("standardized", samples // 5)):
            r, q = walk_sample(window, series, n, np.random.default_rng([20261224, window, series != "walk"]))
            floor = np.sqrt(np.clip(1 - q ** 2, 0, None))
            out.append({"window": window, "series": series, "samples": n, "median": float(np.median(r)),
                        "quantile_1": float(np.quantile(r, 0.01)), "at_or_below_limit": float(np.mean(r <= LIMIT)),
                        "floor_above_limit": float(np.mean(floor > LIMIT)),
                        "smallest_r_minus_floor": float(np.min((r - floor)[q < 1]))})
    return out


def planted_source(samples=400):
    """Detector and plain rule on the same simulated windows; four independent markets, credit planted at 0.97 or not."""
    rows = []
    for i, others in enumerate(OTHERS):
        for source in (0.97, None):
            rng = np.random.default_rng([20261225, i, source is None])
            credit = named = 0
            top = dict.fromkeys("CRV", 0)
            for s in range(samples):
                x, idx = layer_test.simulated(others, source, rng)
                found = layer_test.label(x, idx, seed=s)
                credit += found == "credit_to_equity"
                named += found in layer_test.SOURCES
                m = layer_test.measure(x, idx)
                top[max("CRV", key=lambda k: m[f"rho_{k}"])] += 1
            rows.append({"others": others, "planted": source is not None, "samples": samples,
                         "detector_names_credit": credit / samples, "detector_names_a_source": named / samples,
                         "most_persistent": {k: v / samples for k, v in top.items()}})
    return rows


def main(argv):
    name, result = (("planted_source", planted_source) if "--planted" in argv else ("random_walks", random_walks))
    out = result()
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
