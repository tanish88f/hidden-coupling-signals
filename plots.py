"""Draw the figure and the paper's tables from the saved results. Run: python plots.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES, TAB = ROOT / "results", ROOT / "paper" / "tables"
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
TARGETS = {"change_ahead": "Change in 63-day correlation", "next_correlation": "Correlation, next 21 days"}
PERIODS = {"to April 2021": "2005 to Apr 2021", "from May 2021": "May 2021 to Oct 2026", "all days": "All days"}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED, labelsize=9.5)


def summary(layer, tail):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.1, 1]})
    on = [p for p in layer["planted"] if p["planted"]]
    a.plot([p["base"] for p in on], [100 * p["credit_named"] for p in on], "o-", color=BLUE, lw=2, ms=8, mec="white", mew=1.3)
    real = layer["persistence"]["all days"]["median"].values()
    a.axvspan(min(real), max(real), color=ORANGE, alpha=0.3, lw=0)
    a.text(min(real) - 0.012, 88, "real\nmarkets", fontsize=9.5, ha="right", va="center")
    a.set_ylim(-4, 104)
    a.set_xlim(0.27, 1.0)
    a.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    a.set_xlabel("how much of a move the other markets keep the next day", fontsize=9.5, color=MUTED)
    a.set_title("LCP: how often it finds a planted source", loc="left", fontsize=11, pad=10)
    style(a)

    rows = [(t, p) for t in TARGETS for p in ("to April 2021", "from May 2021")]
    cell = [tail[t][p] for t, p in rows]
    x = np.array([0, 1, 2.5, 3.5])
    low, high = (np.array([100 * c[k] for c in cell]) for k in ("moved_5th", "moved_95th"))
    b.bar(x, high - low, bottom=low, width=0.5, color="#dedede", label="same signal, moved in time (90%)")
    b.plot(x, [100 * c["gain"] for c in cell], "o", color=BLUE, ms=9, mec="white", mew=1.3, label="signal")
    b.axhline(0, color=MUTED, lw=0.9)
    b.set_xticks(x, ["to Apr\n2021", "after"] * 2)
    span = high.max() - low.min()
    b.set_ylim(low.min() - 0.05 * span, high.max() + 0.42 * span)
    for m, t in ((0.5, "change in\ncorrelation"), (3.0, "next month's\ncorrelation")):
        b.text(m, high.max() + 0.06 * span, t, ha="center", va="bottom", fontsize=9.5)
    b.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    b.set_title("SESL: variance explained beyond simple\nstatistics, percentage points", loc="left", fontsize=11, pad=10)
    b.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, handletextpad=0.5, columnspacing=1.4)
    style(b)
    fig.tight_layout(w_pad=3)
    fig.savefig(ROOT / "figures" / "summary.png", dpi=200, bbox_inches="tight")
    fig.savefig(ROOT / "paper" / "summary.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def table(name, spec, head, rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (TAB / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
                                     "\\end{tabular}\n", encoding="utf-8", newline="\n")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK})
    TAB.mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    layer, tail = (json.loads((RES / f).read_text()) for f in ("layer_test.json", "tail_forecast.json"))
    summary(layer, tail["history from 1990"])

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
