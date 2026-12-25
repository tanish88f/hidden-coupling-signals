"""Draw the figures and the paper's tables from the saved results. Run: python plots.py

The first figure also draws seeded simulated series; the results it shows are read from results/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DOT, FULL, GREEN, GREY, INK, LIGHT,
                      MUTED, ORANGE, RUSTS, clean, dot, label, plt, save)
from figstyle import rows as names

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "analysis"), str(ROOT / "layers")]
import layer_test  # noqa: E402
from persistence_check import LIMIT, lag_one, walk_sample  # noqa: E402
from tail_state import expanding_z  # noqa: E402

RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
TARGETS = {"change_ahead": "Change in 63-day correlation", "next_correlation": "Correlation, next 21 days"}
PERIODS = {"to April 2021": "2005 to Apr 2021", "from May 2021": "May 2021 to Oct 2026", "all days": "All days"}
MARKETS = {"E": "equities", "C": "credit", "R": "rates", "V": "volatility"}
HUES = {"E": BLUE, "C": ORANGE, "R": GREEN, "V": "#6b6f75"}
minus = lambda s: s.replace("-", "−")  # noqa: E731


def load(name):
    return json.loads((RES / name).read_text())


def axes(fig, left, bottom, width, height, **kw):
    """Axes placed in inches, so that panels share edges exactly."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kw)


def head(fig, x, y, letter, title):
    w, h = fig.get_size_inches()
    fig.text(x / w, y / h, f"({letter})  {title}", fontsize=8, va="baseline", ha="left")


def ar_sample(phi, samples, rng, window=200, burn=300):
    e = rng.standard_normal((samples, window + burn))
    s = np.zeros_like(e)
    for k in range(1, window + burn):
        s[:, k] = phi * s[:, k - 1] + e[:, k]
    return s[:, -window:]


# ---------------------------------------------------------------- the two limits of the persistence check
def principle():
    fig = plt.figure(figsize=(FULL, 2.45))
    rng = np.random.default_rng(20261226)

    # (a) the floor of Theorem 1
    a = axes(fig, .42, .42, 1.90, 1.68)
    q = np.linspace(0, 1, 400)
    floor = np.sqrt(1 - q ** 2)
    a.fill_between(q, floor, 1.05, color=LIGHT, lw=0)
    a.plot(q, floor, color=INK, lw=1.2)
    a.axhline(LIMIT, color=INK, lw=.9, ls=DASH)
    edge = np.sqrt(1 - LIMIT ** 2)
    a.plot([edge, edge], [0, LIMIT], color=INK, lw=.7, ls=DOT)
    for phi, col, text, x, y in ((0.3, GREY, "persistence\n0.3", 1.20, .47), (LIMIT, BLUES[2], "0.75", .80, .83)):
        r, c = lag_one(ar_sample(phi, 500, rng))
        a.plot(c, r, "o", ms=1.6, mew=0, color=col, alpha=.6)
        label(a, x, y, text, color=col, ha="center", va="bottom", fontsize=6.8, linespacing=1.1)
    r, c = walk_sample(200, "standardized", 500, rng)
    a.plot(c, r, "o", ms=1.6, mew=0, color=RUSTS[2], alpha=.6)
    label(a, .24, 1.0, "random walks", color=RUSTS[2], fontsize=6.8, va="bottom")
    label(a, .02, LIMIT - .02, "limit 0.75", va="top", fontsize=6.8)
    label(a, .52, .60, "floor\n$\\sqrt{1-q^2}$", ha="right", va="top", fontsize=6.8, linespacing=1.15)
    a.set_xlim(0, 1.36)
    a.set_ylim(0, 1.06)
    a.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
    a.set_xticks([0, .5, edge, 1], ["0", "0.5", "0.66", "1"])
    a.set_xlabel("daily changes relative to the series, $q$", labelpad=1)
    a.set_ylabel(r"lag-one correlation $r$", labelpad=1)
    clean(a)

    # (b) what one window of 200 days measures
    b = axes(fig, 2.66, .42, 2.10, 1.68)
    bins = np.linspace(.1, 1.0, 181)
    for phi, col, text, x, y in ((0.3, GREY, "true 0.3", .30, 7), (LIMIT, BLUES[2], "true 0.75", .66, 10.5),
                                 (0.97, BLUES[4], "0.97", .915, 17), (1.0, RUSTS[2], "random walk", .90, 37)):
        r = lag_one(ar_sample(phi, 20_000, rng, burn=300))[0]
        density = np.histogram(r, bins=bins, density=True)[0]
        b.stairs(density, bins, fill=True, color=col, alpha=.22)
        b.stairs(density, bins, color=col, lw=.9)
        label(b, x, y, text, color=col, ha="center", va="bottom", linespacing=1.0, fontsize=6.8)
    b.axvline(LIMIT, color=INK, lw=.9, ls=DASH)
    for v in load("layer_test.json")["persistence"]["all days"]["median"].values():
        b.plot([v, v], [-4.2, -0.8], color=INK, lw=.9, zorder=4)
    label(b, .12, 44, "ticks at the foot: medians\nof the four real markets", color=MUTED, va="top", fontsize=6.6,
          linespacing=1.15)
    b.set_xlim(.1, 1.02)
    b.set_ylim(-4.6, 45)
    b.axhline(0, color="#3c3f43", lw=.5)
    b.set_yticks([])
    b.set_xlabel(r"$r$ measured in 200 days", labelpad=1)
    clean(b)
    b.spines["left"].set_visible(False)

    # (c) naming the planted source
    c = axes(fig, 5.14, .42, 1.78, 1.68)
    rows = [row for row in load("planted_source.json") if row["planted"]]
    x = [row["others"] for row in rows]
    c.axhline(100 / 3, color=INK, lw=.8, ls=DOT)
    label(c, .29, 100 / 3 - 3, "1 in 3", va="top", fontsize=6.8)
    y = [100 * row["most_persistent"]["C"] for row in rows]
    c.plot(x, y, color=GREEN, lw=1.1, ls=DASH)
    dot(c, x, y, GREEN, 3.8, hollow=True)
    y = [100 * row["detector_names_credit"] for row in rows]
    c.plot(x, y, color=INK)
    dot(c, x, y, INK, 3.8)
    label(c, .29, 88, "detector", va="top")
    label(c, .99, 39, "most persistent\nof three", color=GREEN, va="bottom", ha="right", fontsize=6.8, linespacing=1.1)
    c.set_xlim(.27, 1)
    c.set_ylim(-3, 104)
    c.set_yticks([0, 50, 100])
    c.set_xlabel("persistence of the other markets", labelpad=1)
    c.set_ylabel("credit named (% of samples)", labelpad=0)
    clean(c)

    head(fig, .02, 2.28, "a", "a smooth series passes")
    head(fig, 2.50, 2.28, "b", "what a window can measure")
    head(fig, 4.82, 2.28, "c", "naming a planted source")
    save(fig, "principle", FIG, ROOT / "figures/principle.png")


# ---------------------------------------------------------------- the detector on real markets
def real():
    fig = plt.figure(figsize=(FULL, 2.15))
    a = axes(fig, .46, .40, 5.60, 1.62)
    d = pd.read_csv(RES / "layer_windows.csv", parse_dates=["date"])
    for start, end in layer_test.EVENTS.values():
        a.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#ededee", lw=0)
    for m in MARKETS:
        a.plot(d.date, d[f"rho_{m}"], "o", color=HUES[m], ms=1.8, mew=0, alpha=.8)
    a.axhline(LIMIT, color=INK, lw=.9, ls=DASH)
    below = d[[f"rho_{m}" for m in MARKETS]].le(LIMIT).any(axis=1)
    assert below.sum() == 2 and not d.period[below].isin(list(layer_test.EVENTS)).any()  # as the caption says
    label(a, pd.Timestamp("2007-09-01"), LIMIT - .006, "the detector's limit, 0.75", va="top")
    a.set_ylim(.70, 1.005)
    a.set_xlim(pd.Timestamp("2007-06-01"), pd.Timestamp("2023-12-01"))
    years = (2008, 2012, 2016, 2020)
    a.set_xticks([pd.Timestamp(f"{y}-01-01") for y in years], [str(y) for y in years])
    a.set_yticks([.7, .8, .9, 1.0])
    a.set_ylabel(r"$r$ in each window", labelpad=1)
    a.set_xlabel("end of window (crises shaded)", labelpad=1)
    clean(a)
    for i, (m, name) in enumerate(MARKETS.items()):
        x, y = (pd.Timestamp("2008-06-01"), .803) if i < 2 else (pd.Timestamp("2013-09-01"), .803)
        dot(a, x, y - .028 * (i % 2), HUES[m], 3.6)
        label(a, x + pd.Timedelta(days=150), y - .028 * (i % 2), name, color=HUES[m], va="center")

    layer = load("layer_test.json")
    s = axes(fig, 6.22, .40, .70, 1.62)
    for k, kind in enumerate(("events", "shuffled")):
        for m in MARKETS:
            dot(s, k, layer["persistence"][kind]["median"][m], HUES[m], 4.2)
    s.axhline(LIMIT, color=INK, lw=.9, ls=DASH)
    s.set_xlim(-.6, 1.6)
    s.set_ylim(.70, 1.005)
    s.set_yticks([])
    s.set_xticks([0, 1], ["crises", "shuffled"], fontsize=6.6)
    s.tick_params(length=0)
    s.set_xlabel("medians", labelpad=1)
    clean(s)
    s.spines["left"].set_visible(False)
    save(fig, "real", FIG)


# ---------------------------------------------------------------- the tail-state test
def forecast_test(tail):
    fig = plt.figure(figsize=(FULL, 1.95))
    b = axes(fig, 1.62, .36, 2.55, 1.30)
    ticks, text = [], []
    at = 0.0
    for t in TARGETS:
        for p, short in (("to April 2021", "to Apr 2021"), ("from May 2021", "after"), ("all days", "all days")):
            for start, col, marker, shift in (("history from 1990", BLUE, "o", .19), ("history from 2000", ORANGE, "D", -.19)):
                q = tail[start][t][p]
                b.fill_between([100 * q["moved_5th"], 100 * q["moved_95th"]], at + shift - .16, at + shift + .16,
                               color=BAND_BLUE if col == BLUE else BAND_ORANGE, lw=0)
                b.plot([100 * q["moved_median"]] * 2, [at + shift - .16, at + shift + .16], color=GREY, lw=.8)
                dot(b, 100 * q["gain"], at + shift, col, 3.6, marker=marker)
            ticks.append(at)
            text.append(short)
            at -= 1.0
        at -= .7
    b.axvline(0, color=INK, lw=.8, zorder=1)
    names(b, text, ticks)
    b.set_ylim(at + 1.2, .55)
    b.set_xlim(-8, 4)
    b.set_xticks([-8, -6, -4, -2, 0, 2, 4], ["−8", "−6", "−4", "−2", "0", "2", "4"])
    b.set_xlabel("$R^2$ added by the signal (points)", labelpad=1)
    clean(b, "x")
    b.spines["left"].set_visible(False)
    w, h = fig.get_size_inches()
    for yy, name in ((-1.0, "change in\ncorrelation"), (-4.7, "next month's\ncorrelation")):
        px = b.transData.transform((0, yy))[1] / fig.dpi
        fig.text(.08 / w, px / h, name, fontsize=7, va="center", linespacing=1.15)
    dot(b, [], [], BLUE, 3.6, label="data from 1990")
    dot(b, [], [], ORANGE, 3.6, marker="D", label="from 2000")
    b.legend(loc="lower left", handletextpad=.1, labelspacing=.15, borderaxespad=.1, fontsize=6.6)

    c = axes(fig, 4.72, .36, 2.20, 1.30)
    for t, col, marker, name in (("change_ahead", BLUES[4], "o", "change in correlation"),
                                 ("next_correlation", BLUES[1], "s", "next month's correlation")):
        q = tail["history from 1990"][t]
        share = [100 * p["share"] for p in q["planted"]]
        gain = [100 * p["median_gain"] for p in q["planted"]]
        c.plot(share, gain, color=col)
        dot(c, share, gain, col, 4.4, marker=marker, label=name)
        for s, g, p in zip(share, gain, q["planted"]):
            text = f"{100 * p['found']:.1f}%" if .99 < p["found"] < 1 else f"{100 * p['found']:.0f}%"
            up = t == "change_ahead"
            label(c, s + (-.15 if up else .2), g + (.35 if up else -.35), text, color=col, ha="right" if up else "left",
                  va="bottom" if up else "top", fontsize=6.4)
    top = max(tail["history from 1990"][t]["all days"]["moved_95th"] for t in TARGETS)
    bottom = min(tail["history from 1990"][t]["all days"]["moved_5th"] for t in TARGETS)
    c.axhspan(100 * bottom, 100 * top, color=LIGHT, lw=0, zorder=0)
    c.axhline(0, color=INK, lw=.8)
    for t, col, marker in (("change_ahead", BLUES[4], "o"), ("next_correlation", BLUES[1], "s")):
        dot(c, 0, 100 * tail["history from 1990"][t]["all days"]["gain"], col, 4.4, marker=marker, hollow=True,
            clip_on=False, zorder=5)
    c.set_xlim(0, 11)
    c.set_ylim(-1.8, 12.5)
    c.set_xticks([0, 1, 2, 5, 10])
    c.set_yticks([0, 5, 10])
    c.set_xlabel("share planted in what is left over (%)", labelpad=1)
    c.set_ylabel("$R^2$ added (points)", labelpad=1)
    c.legend(loc="upper left", handletextpad=.1, labelspacing=.15, borderaxespad=.1, fontsize=6.6)
    label(c, 10.9, -1.55, "hollow: the real signal", color=MUTED, ha="right", fontsize=6.4)
    clean(c)
    head(fig, .02, 1.80, "a", "every forecast against moved copies")
    head(fig, 4.36, 1.80, "b", "how often a planted signal is found")
    save(fig, "forecast", FIG)


# ---------------------------------------------------------------- the July comparison
def july(r):
    """What the July comparison really measured."""
    s = pd.read_csv(ROOT / "record" / "july-2026" / "hc_lite.csv.gz", index_col=0, parse_dates=True)
    fig = plt.figure(figsize=(COL, 3.0))
    first_eval, last = pd.Timestamp("2005-01-01"), pd.Timestamp("2021-04-30")
    j = r["as_in_july"]
    start = {k: pd.Timestamp(j[k]) for k in ("first_row_simple", "first_row_signal")}
    lines = [("simple", start["first_row_simple"], j["simple"], GREY),
             ("simple, same years", start["first_row_signal"], j["simple_same_rows"], BLUE),
             ("with signal", start["first_row_signal"], j["with_signal"], ORANGE),
             ("broken part removed", start["first_row_signal"], r["repaired"]["with_signal"], RUSTS[0])]
    y = [3, 2, 1, 0]
    a, b = axes(fig, 1.10, 1.78, 1.28, .92), axes(fig, 2.50, 1.78, .80, .92)
    a.axvspan(first_eval, last, color=BAND_BLUE, lw=0)
    for (name, begin, value, col), yy in zip(lines, y):
        a.plot([begin, last], [yy, yy], color=col, lw=4.6, solid_capstyle="butt")
        b.barh(yy, 100 * value, height=.52, color=col)
        b.text(100 * value + .6, yy, f"{100 * value:.1f}", va="center", fontsize=7)
    names(a, [n for n, *_ in lines], y)
    a.set_xlim(pd.Timestamp("2000-06-01"), last)
    a.set_xticks([pd.Timestamp(f"{v}-01-01") for v in (2001, 2005, 2013, 2021)], ["’01", "’05", "’13", "’21"])
    label(a, pd.Timestamp("2013-03-01"), 3.62, "forecasts", color=BLUES[4], ha="center", va="center", fontsize=6.6)
    b.set_yticks([])
    b.set_xlim(0, 19.5)
    b.set_xticks([0, 10])
    for ax in (a, b):
        ax.set_ylim(-.5, 3.85)
        clean(ax)
        ax.spines["left"].set_visible(False)
    a.set_xlabel("data used to fit", labelpad=1)
    b.set_xlabel("$R^2$ (%)", labelpad=1)

    part = expanding_z(s.giant).loc["2000":]
    c = axes(fig, .62, .34, 2.68, .80)
    c.plot(part.index, part, color=ORANGE, lw=.8)
    c.axhline(0, color=INK, lw=.6)
    low = part.idxmin()
    dot(c, low, part.min(), ORANGE, 3.8)
    label(c, low + pd.Timedelta(days=200), part.min() + 8, minus(f"{part.min():.0f} on {low.day} {low:%B %Y}"), va="bottom")
    c.set_xlim(pd.Timestamp("2000-01-01"), last)
    c.set_ylim(-285, 40)
    c.set_yticks([-200, -100, 0], ["−200", "−100", "0"])
    c.set_ylabel("standard\ndeviations", labelpad=1, linespacing=1.1)
    clean(c)
    head(fig, .02, 2.84, "a", "unequal training years made most of the loss")
    head(fig, .02, 1.26, "b", "the broken part: size of the largest cluster")
    save(fig, "july", FIG)


def table(name, spec, header, body_rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in body_rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
                                     "\\end{tabular}\n", encoding="utf-8", newline="\n")


def percent(v, samples):
    if v == 0:
        return "none"
    if v * samples <= 9:
        return f"{round(v * samples)} paths"
    return f"{100 * v:.2g}\\%" if v < 0.0995 else f"{100 * v:.0f}\\%"


def tables(layer, tail):
    pc = lambda v: f"{100 * v:.0f}\\%"
    p = layer["persistence"]
    body = [[f"Median $r$, {n}"] + [f"{p[k]['median'][m]:.2f}" for k in ("events", "shuffled")]
            for m, n in zip("ECRV", ("equities", "credit", "rates", "volatility"))]
    body += [["All four above 0.75"] + [pc(p[k]["all_above_0.75"]) for k in ("events", "shuffled")],
             ["Lead over the other markets, 95th percentile"] + [f"{p[k]['gap_quantiles'][2]:.3f}" for k in ("events", "shuffled")]]
    table("persistence", "@{}lcc@{}", "& Ten episodes & Shuffled days", body)

    walks = {(w["window"], w["series"]): w for w in load("random_walks.json")}
    body = []
    for window in (50, 100, 200, 500):
        row = [str(window)]
        for series in ("walk", "standardized"):
            w = walks[window, series]
            row += [f"{w['median']:.3f}", f"{w['quantile_1']:.2f}", percent(w["at_or_below_limit"], w["samples"])]
        body.append(row)
    table("walks", "@{}r@{\\hspace{6pt}}ccc@{\\hspace{6pt}}ccc@{}",
          "& \\multicolumn{3}{c}{Random walk} & \\multicolumn{3}{c}{Standardized} \\\\\n"
          "Days & median & 1\\% & $\\le0.75$ & median & 1\\% & $\\le0.75$", body)

    body = []
    for t, name in TARGETS.items():
        body.append([f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{name}}}}}"])
        for k, period in PERIODS.items():
            c = tail[t][k]
            body.append([period.replace(" to ", "--") if k != "all days" else period, f"{c['days']:,}".replace(",", "{,}"),
                         f"{c['simple']:.3f}", f"${c['gain']:+.3f}$", f"${c['moved_5th']:+.3f}$ to ${c['moved_95th']:+.3f}$",
                         f"{c['p']:.2f}"])
    table("forecast", "@{}lccccc@{}", "& Days & Simple & Signal adds & Moved copies add, 90\\% & $p$", body)


def main():
    TAB.mkdir(exist_ok=True)
    layer, tail = load("layer_test.json"), load("tail_forecast.json")
    principle()
    real()
    forecast_test(tail)
    july(load("july_check.json"))
    tables(layer, tail["history from 1990"])


if __name__ == "__main__":
    main()
