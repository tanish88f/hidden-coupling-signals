"""Draw the figures and the paper's tables from the saved results. Run: python plots.py

The mechanism figure also draws a few seeded simulations with the repository's own simulator and detector.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DOT, FULL, GREEN, GREY, INK, LIGHT,
                      MUTED, ORANGE, RUSTS, SEQ_BLUE, clean, dot, label, plt, save)
from figstyle import rows as names

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "analysis"), str(ROOT / "layers")]
import cfp_estimator as estimator  # noqa: E402
import layer_test  # noqa: E402
from tail_state import expanding_z  # noqa: E402

RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
TARGETS = {"change_ahead": "Change in 63-day correlation", "next_correlation": "Correlation, next 21 days"}
PERIODS = {"to April 2021": "2005 to Apr 2021", "from May 2021": "May 2021 to Oct 2026", "all days": "All days"}
MARKETS = {"E": "equities", "C": "credit", "R": "rates", "V": "volatility"}
HUES = {"E": BLUE, "C": ORANGE, "R": GREEN, "V": "#6b6f75"}
LIMIT = 0.75
minus = lambda s: s.replace("-", "−")  # noqa: E731


def axes(fig, left, bottom, width, height, **kw):
    """Axes placed in inches, so that panels share edges exactly."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kw)


def head(fig, x, y, letter, title):
    w, h = fig.get_size_inches()
    fig.text(x / w, y / h, f"({letter})  {title}", fontsize=8, va="baseline", ha="left")


# ---------------------------------------------------------------- how the layer detector sees, and why it cannot
def lcp(layer):
    fig = plt.figure(figsize=(FULL, 4.3))
    real = layer["persistence"]["all days"]["median"]
    lo, hi = min(real.values()), max(real.values())

    # (a) what a persistence means
    a = axes(fig, .42, 2.50, 2.60, 1.42)
    t = np.linspace(0, 40, 400)
    a.axhline(0.5, color=INK, lw=.7, ls=DASH)
    for rho, col, text, x, y in ((LIMIT, INK, "limit 0.75:\nhalf gone in 2.4 days", 4.4, .29),
                                 (lo, BLUES[1], f"{lo:.2f}: in {np.log(.5) / np.log(lo):.0f} days", 27.5, .045),
                                 (hi, BLUES[4], f"{hi:.2f}: in {np.log(.5) / np.log(hi):.0f} days", 25, .60)):
        a.plot(t, rho ** t, color=col, lw=1.3)
        half = np.log(.5) / np.log(rho)
        a.plot([half, half], [0, .5], color=col, lw=.7, ls=DOT)
        dot(a, half, .5, col, 4.2)
        label(a, x, y, text, color=col, va="bottom", linespacing=1.1)
    a.fill_between(t, 0, LIMIT ** t, color=LIGHT, lw=0)
    label(a, .6, .07, "reverts", color=MUTED, fontsize=6.6)
    a.set_xlim(0, 40)
    a.set_ylim(0, 1.02)
    a.set_yticks([0, .5, 1], ["0", "half", "all"])
    a.set_xlabel("days after a move", labelpad=1)
    a.set_ylabel(r"share of the move left, $\rho^{t}$", labelpad=0)
    clean(a)

    # (b) what 200 days can measure
    b = axes(fig, 3.62, 2.50, 3.30, 1.42)
    rng = np.random.default_rng(20261223)
    bins = np.linspace(.1, 1.0, 181)
    for phi, col, name, x, y in ((0.3, GREY, "true 0.3", .30, 6.6), (LIMIT, INK, "true 0.75", .665, 10.2),
                                 (0.97, BLUES[2], "0.97", .925, 17), (1.0, RUSTS[2], "random\nwalk", .997, 37)):
        e = rng.standard_normal((20000, 500))
        s = np.zeros_like(e)
        for k in range(1, 500):
            s[:, k] = phi * s[:, k - 1] + e[:, k]
        w = s[:, -200:]
        w = w - w.mean(1, keepdims=True)
        u, v = w[:, :-1], w[:, 1:]
        r = ((u - u.mean(1, keepdims=True)) * (v - v.mean(1, keepdims=True))).mean(1) / (u.std(1) * v.std(1))
        density = np.histogram(r, bins=bins, density=True)[0]
        b.stairs(density, bins, fill=True, color=col, alpha=.22)
        b.stairs(density, bins, color=col, lw=.9)
        label(b, x, y, name, color=col, ha="center", va="bottom", linespacing=1.0, fontsize=6.8)
    b.axvline(LIMIT, color=INK, lw=.9, ls=DASH)
    label(b, LIMIT - .01, 36, "limit", ha="right")
    for m, v in real.items():
        b.plot([v, v], [0, 5.0], color=HUES[m], lw=1.1, zorder=4)
    label(b, .12, 36, "ticks at the foot: medians of\nthe four real markets", color=MUTED, va="top", fontsize=6.6, linespacing=1.15)
    b.set_xlim(.1, 1.015)
    b.set_ylim(0, 45)
    b.set_yticks([])
    b.set_xlabel(r"persistence $\rho$ measured in one window of 200 days", labelpad=1)
    clean(b)
    b.spines["left"].set_visible(False)

    # (c) the factors the detector reads, in simulated markets with credit planted at 0.97
    for base, y0 in ((0.3, 1.14), (0.95, .38)):
        x, idx = layer_test.simulated(base, 0.97, np.random.default_rng(7))
        left = estimator.breadth_gated_purge(x, idx, 2.9)[0]
        ax = axes(fig, .42, y0, 2.60, .60)
        text = []
        for m in "ERVC":
            f = estimator._layer_top_factor(left, idx, m)
            f = f * np.sign(np.dot(f, x[:, idx[m]].mean(1))) / f.std()
            ax.plot(f, color=ORANGE if m == "C" else GREY, lw=1.0 if m == "C" else .55, alpha=1 if m == "C" else .75, zorder=3 if m == "C" else 2)
            text.append(float(np.corrcoef(f[:-1], f[1:])[0, 1]))
        others = text[:3]
        ax.set_xlim(0, 199)
        ax.set_ylim(-3.6, 5.4)
        ax.set_yticks([-3, 0, 3], ["−3", "0", "3"])
        clean(ax)
        label(ax, 1, 5.3, f"others revert at {base:g}: measured {min(others):.2f} to {max(others):.2f}", color="#55585c", va="top", fontsize=6.8)
        label(ax, 198, 5.3, f"credit {text[3]:.2f}", color=ORANGE, va="top", ha="right", fontsize=6.8)
        if y0 > 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("day in the window", labelpad=1)
    w, h = fig.get_size_inches()
    fig.text(.10 / w, 1.06 / h, "market factor", rotation=90, va="center", ha="center", fontsize=7.2)

    # (d) the map of the detector
    m = pd.read_csv(RES / "layer_map.csv").pivot(index="source", columns="others", values="credit_named")
    d = axes(fig, 4.10, .38, 2.45, 1.45)
    im = d.imshow(100 * m.to_numpy(), cmap=SEQ_BLUE, vmin=0, vmax=110, aspect="auto", origin="lower")
    for (i, j), v in np.ndenumerate(100 * m.to_numpy()):
        d.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.2, color="white" if v > 55 else INK)
    d.set_xticks(range(m.shape[1]), [f"{v:g}".lstrip("0") for v in m.columns])
    d.set_yticks(range(m.shape[0]), [f"{v:g}".lstrip("0") for v in m.index])
    d.tick_params(length=0, pad=2, labelsize=6.6)
    d.set_xlabel("persistence of the other markets", labelpad=1)
    d.set_ylabel("persistence of the planted source", labelpad=1)
    for side in d.spines.values():
        side.set_visible(False)
    col = m.shape[1] - 1
    d.add_patch(plt.Rectangle((col - .5, -.5), 1, m.shape[0], fill=False, ec=ORANGE, lw=1.5, clip_on=False))
    d.text(col + .62, (m.shape[0] - 1) / 2, f"real markets\n({lo:.2f} to {hi:.2f})", rotation=90, color=ORANGE,
           ha="left", va="center", fontsize=6.8, linespacing=1.1)

    head(fig, .02, 4.12, "a", "what a persistence means")
    head(fig, 3.40, 4.12, "b", "what a window can measure")
    head(fig, .02, 2.00, "c", "simulated markets, credit planted at 0.97")
    head(fig, 3.60, 2.00, "d", "credit named (% of simulated samples)")
    save(fig, "lcp", FIG)


# ---------------------------------------------------------------- main results
def summary(layer, tail):
    fig = plt.figure(figsize=(FULL, 2.5))
    a, b, c = axes(fig, .40, .42, 2.05, 1.62), axes(fig, 3.52, .42, 1.50, 1.62), axes(fig, 5.52, .42, 1.42, 1.62)

    d = pd.read_csv(RES / "layer_windows.csv", parse_dates=["date"])
    for start, end in layer_test.EVENTS.values():
        a.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#ededee", lw=0)
    for m in MARKETS:
        a.plot(d.date, d[f"rho_{m}"], "o", color=HUES[m], ms=1.7, mew=0, alpha=.8)
    a.axhline(LIMIT, color=INK, lw=.9, ls=DASH)
    below = d[[f"rho_{m}" for m in MARKETS]].le(LIMIT).any(axis=1)
    assert below.sum() == 2 and not d.period[below].isin(list(layer_test.EVENTS)).any()  # as the caption says
    label(a, pd.Timestamp("2007-09-01"), LIMIT - .006, "the detector's limit, 0.75", va="top")
    a.set_ylim(.70, 1.005)
    a.set_xlim(pd.Timestamp("2007-06-01"), pd.Timestamp("2023-12-01"))
    a.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2008, 2012, 2016, 2020)], ["2008", "2012", "2016", "2020"])
    a.set_yticks([.7, .8, .9, 1.0])
    a.set_ylabel(r"persistence $\rho$ in each window", labelpad=1)
    a.set_xlabel("end of window (crises shaded)", labelpad=1)
    clean(a)
    for i, (m, name) in enumerate(MARKETS.items()):
        x, y = (pd.Timestamp("2008-06-01"), .803) if i < 2 else (pd.Timestamp("2013-09-01"), .803)
        dot(a, x, y - .028 * (i % 2), HUES[m], 3.6)
        label(a, x + pd.Timedelta(days=150), y - .028 * (i % 2), name, color=HUES[m], va="center")

    # medians in the ten crises and on the same returns with the days in random order
    s = axes(fig, 2.52, .42, .46, 1.62)
    for k, (kind, col) in enumerate((("events", ORANGE), ("shuffled", BLUE))):
        dot(s, [k] * 4, [layer["persistence"][kind]["median"][m] for m in MARKETS], col, 4.2, hollow=True)
    s.axhline(LIMIT, color=INK, lw=.9, ls=DASH)
    s.set_xlim(-.6, 1.6)
    s.set_ylim(.70, 1.005)
    s.set_yticks([])
    s.set_xticks([])
    for k, (text, col) in enumerate((("crises", ORANGE), ("shuffled", BLUE))):
        label(s, k, .925, text, color=col, rotation=90, ha="center", va="top", fontsize=6.8)
    s.set_xlabel("medians", labelpad=1)
    clean(s)
    s.spines["left"].set_visible(False)

    planted = [q for q in layer["planted"] if q["planted"]]
    nothing = [q for q in layer["planted"] if not q["planted"]]
    base = [q["base"] for q in planted]
    real = layer["persistence"]["all days"]["median"].values()
    b.axvspan(min(real), max(real), color=ORANGE, alpha=.3, lw=0)
    b.plot(base, [100 * q["any_source"] for q in nothing], color=GREY, lw=1.1, ls=DASH)
    dot(b, base, [100 * q["any_source"] for q in nothing], GREY, 3.6, hollow=True)
    b.plot(base, [100 * q["credit_named"] for q in planted], color=BLUE)
    dot(b, base, [100 * q["credit_named"] for q in planted], BLUE, 4.4)
    label(b, .29, 76, "credit planted:\ncredit named", color=BLUE, va="top", linespacing=1.1)
    label(b, .29, 46, "nothing planted:\nsome source named", color="#686d73", va="top", linespacing=1.1)
    label(b, min(real) - .012, 97, "real\nmarkets", color=ORANGE, ha="right", va="top", linespacing=1.1)
    b.set_xlim(.27, 1)
    b.set_ylim(-3, 104)
    b.set_yticks([0, 50, 100])
    b.set_xlabel("persistence of the other markets", labelpad=1)
    b.set_ylabel("simulated samples (%)", labelpad=0)
    clean(b)

    x = np.array([0, 1, 2.4, 3.4])
    cell = [tail[t][q] for t in TARGETS for q in ("to April 2021", "from May 2021")]
    for xi, q in zip(x, cell):
        c.fill_between([xi - .3, xi + .3], 100 * q["moved_5th"], 100 * q["moved_95th"], color=LIGHT, lw=0)
        c.plot([xi - .3, xi + .3], [100 * q["moved_median"]] * 2, color=GREY, lw=.9)
    c.axhline(0, color=INK, lw=.8)
    dot(c, x, [100 * q["gain"] for q in cell], BLUE, 4.8)
    c.set_xticks(x, ["to Apr\n2021", "after"] * 2)
    c.tick_params(axis="x", length=0)
    c.set_xlim(-.55, 3.95)
    c.set_ylim(-2.9, 3.6)
    c.set_yticks([-2, 0, 2])
    for m, text in ((.5, "change in\ncorrelation"), (2.9, "next month's\ncorrelation")):
        c.text(m, 2.35, text, ha="center", va="bottom", fontsize=6.8, linespacing=1.1)
    c.set_ylabel("$R^2$ added (points)", labelpad=0)
    clean(c)
    head(fig, .02, 2.30, "a", "crisis or calm, above the limit")
    head(fig, 3.18, 2.30, "b", "a planted source")
    head(fig, 5.18, 2.30, "c", "the tail-state signal")
    w, h = fig.get_size_inches()
    fig.text(6.23 / w, 2.13 / h, "dot: signal; grey: moved copies, 90%", ha="center", fontsize=6.2, color=MUTED)
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


# ---------------------------------------------------------------- the tail-state test in full
def forecast_test(tail):
    fig = plt.figure(figsize=(FULL, 3.85))
    f = pd.read_csv(RES / "tail_features.csv", index_col=0, parse_dates=True)
    fresh, end = pd.Timestamp("2021-05-01"), f.index[-1]
    for column, y0, height, col, name in (("signal", 2.84, .64, BLUE, "tail-state signal"), ("correlation", 2.16, .56, INK, "63-day correlation")):
        ax = axes(fig, .46, y0, 6.48, height)
        ax.axvspan(fresh, end, color=BAND_BLUE, lw=0)
        ax.plot(f.index, f[column], color=col, lw=.5)
        ax.set_xlim(pd.Timestamp("1991-06-01"), end)
        clean(ax)
        ax.set_ylabel(name.replace(" ", "\n", 1), labelpad=2, linespacing=1.1)
        if column == "signal":
            ax.set_xticklabels([])
            ax.set_ylim(-2.2, 5.3)
            label(ax, fresh + pd.Timedelta(days=60), 5.2, "after the July study's\ndata ended", color=BLUES[4], va="top", fontsize=6.8, linespacing=1.1)
        else:
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])

    b = axes(fig, 1.62, .36, 2.55, 1.30)
    y, ticks, text = [], [], []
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
    for t, col, marker, name in (("change_ahead", BLUES[4], "o", "change in correlation"), ("next_correlation", BLUES[1], "s", "next month's correlation")):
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
        dot(c, 0, 100 * tail["history from 1990"][t]["all days"]["gain"], col, 4.4, marker=marker, hollow=True, clip_on=False, zorder=5)
    c.set_xlim(0, 11)
    c.set_ylim(-1.8, 12.5)
    c.set_xticks([0, 1, 2, 5, 10])
    c.set_yticks([0, 5, 10])
    c.set_xlabel("share planted in what is left over (%)", labelpad=1)
    c.set_ylabel("$R^2$ added (points)", labelpad=1)
    c.legend(loc="upper left", handletextpad=.1, labelspacing=.15, borderaxespad=.1, fontsize=6.6)
    label(c, 10.9, -1.55, "hollow: the real signal", color=MUTED, ha="right", fontsize=6.4)
    clean(c)
    head(fig, .02, 3.68, "a", "the signal and the correlation it should lead")
    head(fig, .02, 1.78, "b", "every forecast against moved copies")
    head(fig, 4.36, 1.78, "c", "would a real effect be found?")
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


def table(name, spec, head, rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
                                     "\\end{tabular}\n", encoding="utf-8", newline="\n")


def main():
    TAB.mkdir(exist_ok=True)
    layer, tail = (json.loads((RES / f).read_text()) for f in ("layer_test.json", "tail_forecast.json"))
    lcp(layer)
    summary(layer, tail["history from 1990"])
    forecast_test(tail)
    july(json.loads((RES / "july_check.json").read_text()))

    pc = lambda v: f"{100 * v:.0f}\\%"
    p = layer["persistence"]
    rows = [[f"Median persistence, {n}"] + [f"{p[k]['median'][m]:.2f}" for k in ("events", "shuffled")]
            for m, n in zip("ECRV", ("equities", "credit", "rates", "volatility"))]
    rows += [["All four above 0.75"] + [pc(p[k]["all_above_0.75"]) for k in ("events", "shuffled")],
             ["Lead over the other markets, 95th percentile"] + [f"{p[k]['gap_quantiles'][2]:.3f}" for k in ("events", "shuffled")]]
    table("persistence", "@{}lcc@{}", "& Ten events & Shuffled days", rows)
    rows = []
    for t, name in TARGETS.items():
        rows.append([f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{name}}}}}"])
        for k, label in PERIODS.items():
            c = tail["history from 1990"][t][k]
            rows.append([label.replace(" to ", "--") if k != "all days" else label, f"{c['days']:,}".replace(",", "{,}"),
                         f"{c['simple']:.3f}", f"${c['gain']:+.3f}$", f"${c['moved_5th']:+.3f}$ to ${c['moved_95th']:+.3f}$", f"{c['p']:.2f}"])
    table("forecast", "@{}lccccc@{}", "& Days & Simple & Signal adds & Moved copies add, 90\\% & $p$", rows)


if __name__ == "__main__":
    main()
