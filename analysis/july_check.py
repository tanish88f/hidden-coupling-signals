"""Why did the July 2026 study find that the tail-state signal makes forecasts so much worse?

It repeats July's comparison from the saved July signal, then changes one thing at a time.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from public_data import markets  # noqa: E402
from tail_forecast import leftover, r2  # noqa: E402
from tail_state import expanding_z  # noqa: E402

SIMPLE = ["evt_only", "rvol", "dvol", "avg_corr", "corrmom", "pca_conc", "vix", "d_vix", "term", "d_term", "credit", "d_credit"]
SIGNAL = ["left", "change"]


def forecast(y, x, rows, first):
    """July's method: refit every 21 days on all earlier rows, leaving out the last 26 days."""
    p, position = np.full(len(y), np.nan), np.arange(len(y))
    a = np.c_[np.ones(len(y)), x]
    for t in range(first, len(y), 21):
        past = rows & np.isfinite(y) & (position < t - 26)
        if past.sum() >= 500:
            p[t:t + 21] = a[t:t + 21] @ np.linalg.lstsq(a[past], y[past], rcond=None)[0]
    ok = np.isfinite(p) & np.isfinite(y)
    return r2(y[ok], p[ok])


def compare(july, signal):
    d = july.assign(signal=signal).join(markets(), how="inner").loc["2000-01-04":]
    d["corrmom"], d["dvol"] = d.avg_corr - d.avg_corr.shift(21), d.rvol - d.rvol.shift(21)
    d["left"] = leftover(d.signal.to_numpy(), d[["evt_only", "rvol", "avg_corr"]].to_numpy())
    d["change"] = d.signal - d.signal.shift(21)
    z = d[SIMPLE + SIGNAL].apply(expanding_z).clip(-5, 5)
    y = (d.avg_corr.shift(-21) - d.avg_corr).to_numpy()
    own, both = np.isfinite(z[SIMPLE]).all(axis=1).to_numpy(), np.isfinite(z).all(axis=1).to_numpy()
    first = d.index.searchsorted(pd.Timestamp("2005-01-01"))
    return {"simple": forecast(y, z[SIMPLE].to_numpy(), own, first), "simple_same_rows": forecast(y, z[SIMPLE].to_numpy(), both, first),
            "with_signal": forecast(y, z.to_numpy(), both, first),
            "first_row_simple": str(d.index[own][0].date()), "first_row_signal": str(d.index[both][0].date())}


def main():
    july = pd.read_csv(ROOT / "record" / "july-2026" / "hc_lite.csv.gz", index_col=0, parse_dates=True)
    part, late = expanding_z(july.giant), july.HC.loc["2000":]
    repaired = (expanding_z(july.lam2) + expanding_z(july.spec) + expanding_z(-july.mean_dL)) / 3
    out = {"broken_part": {"share_of_days_one_cluster": float((july.giant.dropna() == 1).mean()), "lowest_after_2000": float(part.loc["2000":].min()),
                           "signal_lowest_after_2000": float(late.min()), "date": str(late.idxmin().date()),
                           "usual_spread_of_signal": float(late[late > -4].std())},
           "as_in_july": compare(july, july.HC), "repaired": compare(july, repaired)}
    (ROOT / "results" / "july_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
