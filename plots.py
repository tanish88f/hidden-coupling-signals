"""Draw the figure and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import numpy as np

from figstyle import BLUE, BLUES, COL, FULL, GREY, INK, LIGHT, ORANGE, clean, dot, panel, plt, save
from figstyle import rows as names

ROOT = Path(__file__).resolve().parent
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figs", ROOT / "paper" / "tables"
TARGETS = {"change_ahead": "Change in 63-day correlation", "next_correlation": "Correlation, next 21 days"}
PERIODS = {"to April 2021": "2005 to Apr 2021", "from May 2021": "May 2021 to Oct 2026", "all days": "All days"}
MARKETS = {"E": "equities", "C": "credit", "R": "rates", "V": "volatility"}


def summary(layer, tail):
    fig = plt.figure(figsize=(FULL, 2.35))
    a, b, c = (fig.add_axes([left, .2, width, .65]) for left, width in ((.085, .205), (.36, .25), (.69, .30)))
    p, y = layer["persistence"], np.arange(4)[::-1]
    for k, off, color, label in (("events", .13, ORANGE, "ten crises"), ("shuffled", -.13, BLUE, "shuffled days")):
        dot(a, [p[k]["median"][m] for m in MARKETS], y + off, color, label=label)
    a.axvline(.75, color=INK, lw=.8)
    a.text(.756, -.62, "limit", fontsize=7, va="center")
    names(a, MARKETS.values(), y)
    a.set_xlim(.73, 1)
    a.set_ylim(-.8, 4.1)
    a.set_xticks([.75, 1], ["0.75", "1"])
    a.set_xlabel("persistence, day to day")
    a.legend(loc="upper left", bbox_to_anchor=(.02, 1.05), ncol=1, handletextpad=.1, labelspacing=.2)
    clean(a, "x")
    panel(a, "a", "LCP: crises look like noise", x=-.4)

    on = [q for q in layer["planted"] if q["planted"]]
    real = p["all days"]["median"].values()
    b.axvspan(min(real), max(real), color=ORANGE, alpha=.35, lw=0)
    b.plot([q["base"] for q in on], [100 * q["credit_named"] for q in on], "o-", color=BLUE, ms=4.6, mec="white", mew=.7)
    b.text(min(real) - .012, 88, "real\nmarkets", fontsize=7, ha="right", va="center")
    b.set_xlim(.27, 1)
    b.set_ylim(-3, 104)
    b.set_yticks([0, 50, 100])
    b.set_xlabel("persistence of the other markets")
    b.set_ylabel("planted source found (%)", labelpad=1)
    clean(b)
    panel(b, "b", "LCP: blind where it matters")

    cell = [tail[t][q] for t in TARGETS for q in ("to April 2021", "from May 2021")]
    x = np.array([0, 1, 2.4, 3.4])
    low, high = (np.array([100 * q[k] for q in cell]) for k in ("moved_5th", "moved_95th"))
    c.bar(x, high - low, bottom=low, width=.5, color=LIGHT, label="moved in time, 90%")
    c.axhline(0, color=INK, lw=.8)
    dot(c, x, [100 * q["gain"] for q in cell], BLUE, label="signal")
    c.set_xticks(x, ["to Apr\n2021", "after"] * 2)
    c.set_ylim(-2.9, 4)
    c.set_yticks([-2, 0, 2])
    for m, t in ((.5, "change in\ncorrelation"), (2.9, "next month's\ncorrelation")):
        c.text(m, 2.05, t, ha="center", va="bottom", fontsize=7)
    c.set_ylabel("$R^2$ added (points)", labelpad=1)
    c.legend(loc="upper left", bbox_to_anchor=(-.03, 1.06), ncol=2, handletextpad=.4, columnspacing=1.1)
    clean(c)
    panel(c, "c", "SESL: nothing added")
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def july(r):
    """What the July comparison really measured."""
    r = r["as_in_july"]
    v = [100 * r[k] for k in ("simple", "simple_same_rows", "with_signal")]
    fig = plt.figure(figsize=(COL, 1.35))
    ax = fig.add_axes([.42, .27, .56, .71])
    y = np.array([2, 1, 0])
    ax.hlines(y, 0, v, color=[GREY, BLUES[2], ORANGE], lw=7)
    for yi, vi in zip(y, v):
        ax.text(vi + .3, yi, f"{vi:.1f}", va="center", fontsize=7)
    names(ax, ["simple model,\nfrom 2001", "simple model,\nfrom 2003", "with signal,\nfrom 2003"], y)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(-.5, 2.5)
    ax.set_xlabel("out-of-sample $R^2$ (%)")
    clean(ax, "x")
    save(fig, "july", FIG)


def table(name, spec, head, rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
                                     "\\end{tabular}\n", encoding="utf-8", newline="\n")


def main():
    TAB.mkdir(exist_ok=True)
    layer, tail = (json.loads((RES / f).read_text()) for f in ("layer_test.json", "tail_forecast.json"))
    summary(layer, tail["history from 1990"])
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
