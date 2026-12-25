#!/usr/bin/env python3
"""Rerun the computations behind the paper, compare them with the saved results and with the printed numbers.

    python reproduce.py          random walks, the printed numbers, figures and tables (about a minute)
    python reproduce.py --slow   also the planted-source simulations (a few minutes more)

The market analyses need data that cannot be redistributed. With the data present (python data/fetch_public.py for
the tail-state signal, python data/fetch_prices.py --out data/prices for the detector) they are rerun too; a new
download gives close but not identical values. Saved files are left as they were. Exit code 1 if any check fails.
"""
import csv
import json
import math
import os
import re
import subprocess
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
failures = []


def report(ok, name, note=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({note})" if note else ""), flush=True)
    if not ok:
        failures.append(name)


def same(a, b, tol):
    """Equal structures with numbers equal to the tolerance."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol) or (math.isnan(a) and math.isnan(b))
    return a == b


def parse(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8", newline="") as f:
        def value(v):
            try:
                return float(v)
            except ValueError:
                return v
        return [[value(v) for v in row] for row in csv.reader(f)]


def rerun(script, args, outputs, tol=1e-6, fresh=()):
    """Run a script, compare the files it writes with the saved ones, then put the saved ones back.

    Files named in fresh are removed first, so that the script has to compute them again."""
    paths = [RESULTS / n for n in outputs]
    saved = {p: p.read_bytes() for p in paths}
    try:
        old = {p: parse(p) for p in paths}
        for n in fresh:
            (RESULTS / n).unlink()
        run = subprocess.run([sys.executable, str(ROOT / "analysis" / script), *args], cwd=ROOT, env=ENV,
                             capture_output=True, text=True, errors="replace")
        note = (run.stderr.strip().splitlines() or [""])[-1][:150] if run.returncode else ""
        for p in paths:
            report(run.returncode == 0 and same(old[p], parse(p), tol),
                   f"analysis/{script} reproduces results/{p.name}", note)
    finally:
        for p, data in saved.items():
            p.write_bytes(data)


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def num(x, places=0, rounding=ROUND_HALF_UP):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding))


def pc(share, rounding=ROUND_HALF_UP):
    return num(100 * share, 0, rounding) + r"\%"


def printed_numbers():
    """(what, text that must appear in paper/main.tex) built from the saved results."""
    flat = re.sub(r"\s+", " ", (ROOT / "paper" / "main.tex").read_text(encoding="utf-8"))
    checks = []

    def need(what, text):
        checks.append((what, re.sub(r"\s+", " ", text)))

    layer, tail, july = load("layer_test.json"), load("tail_forecast.json"), load("july_check.json")
    real, rule = layer["real"], layer["second_rule"]
    windows = real["event_windows"] + real["calm_windows"]
    labels = {}
    calm_jumps = 0
    for period, counts in real["labels"].items():
        for k, v in counts.items():
            labels[k] = labels.get(k, 0) + v
        if period.startswith("Calm"):
            calm_jumps += counts.get("exogenous_jump", 0)
    need("detector: sources named", f"names a source in {real['named_a_source']} of {windows} windows")
    need("detector: first checks", f"stops {labels['exogenous_jump']} windows as jumps, including {calm_jumps} of the "
         f"{real['calm_windows']} calm ones, and the second stops {labels['common_factor']} as common shocks")
    need("detector: second rule", f"It fires in {'none' if rule['events_fired'] == 0 else rule['events_fired']} of the "
         f"{real['event_windows']} windows")
    rows = list(csv.DictReader((RESULTS / "layer_windows.csv").open(encoding="utf-8")))
    two = sum(sum(float(r[f"rho_{m}"]) > 0.75 for m in "CRV") >= 2 for r in rows)
    report(two == windows == len(rows), "printed: at least two markets above the limit in every window")
    need("detector: two above", f"In all {windows} windows at least two of credit, rates and volatility exceed 0.75")
    medians = layer["persistence"]["all days"]["median"].values()
    need("real medians", f"The medians in real markets are {num(min(medians), 2)} to {num(max(medians), 2)}")

    walk = next(w for w in load("random_walks.json") if w["window"] == 200 and w["series"] == "walk")
    report(walk["quantile_1"] >= 0.90 and walk["at_or_below_limit"] == 0, "printed: random walks of 200 days")
    samples = f"{walk['samples']:,}".replace(",", "{,}")
    need("random walks", f"the median $r$ of a random walk is {num(walk['median'], 2)}, 99\\% of walks are above 0.90, "
         f"and none of {samples} is at or below 0.75")

    rows = load("planted_source.json")
    planted = {r["others"]: r for r in rows if r["planted"]}
    nothing = [r for r in rows if not r["planted"]]
    plain = [r["most_persistent"]["C"] for r in nothing]
    need("nothing planted: plain rule", f"plain rule names credit in {num(100 * min(plain), 0, ROUND_HALF_UP)} to "
         f"{pc(max(plain))} of samples")
    need("nothing planted: detector", f"detector names credit in at most "
         f"{pc(max(r['detector_names_credit'] for r in nothing), ROUND_CEILING)}")
    need("nothing planted: any source",
         f"some source in up to {pc(max(r['detector_names_a_source'] for r in nothing), ROUND_CEILING)}")
    need("planted: detector", f"names it in {pc(planted[0.3]['detector_names_credit'])} of samples when the other "
         f"markets are at 0.3, {pc(planted[0.75]['detector_names_credit'])} at 0.75 and at most "
         f"{pc(max(r['detector_names_credit'] for o, r in planted.items() if o >= 0.8), ROUND_CEILING)} from 0.8 upward")
    need("planted: plain rule", f"still names credit in {pc(planted[0.9]['most_persistent']['C'])} of samples when the "
         f"others are at 0.9 and {pc(planted[0.95]['most_persistent']['C'])} at 0.95")

    ladder = (ROOT / "record" / "july-2026" / "ladder_results.csv").open(encoding="utf-8")
    saved = {r["target"]: r for r in csv.DictReader(ladder)}
    before = saved["fwd_dcorr21"]
    as_was, fixed = july["as_in_july"], july["repaired"]
    need("July: as reported", f"fell from {num(before['M0_ctrl'], 3)} to {num(before['M1_sesl'], 3)}")
    need("July: repeated", f"Repeating the run gives {num(as_was['simple'], 3)} and {num(as_was['with_signal'], 3)}")
    need("July: same rows", f"On the same rows the simple model scores {num(as_was['simple_same_rows'], 3)}")
    cost = as_was["simple_same_rows"] - as_was["with_signal"]
    need("July: cost", f"costs {num(cost, 3)} and not {num(float(before['M0_ctrl']) - float(before['M1_sesl']), 3)}")
    broken = july["broken_part"]
    need("July: broken part", f"On {num(100 * broken['share_of_days_one_cluster'], 1)}\\% of days all 30 industries")
    need("July: broken size", f"it reached $-{num(-broken['lowest_after_2000'])}$ standard deviations and took the signal "
         f"to $-{num(-broken['signal_lowest_after_2000'])}$, against a usual spread of "
         f"{num(broken['usual_spread_of_signal'], 1)}")
    need("July: repaired", f"Removing it changes July's result little, to {num(fixed['with_signal'], 3)}")

    study = tail["history from 1990"]
    change, level = study["change_ahead"], study["next_correlation"]
    need("forecasts: days", f"in {change['all days']['days']:,} daily forecasts".replace(",", "{,}"))
    need("forecasts: fresh days", f"so the {change['from May 2021']['days']:,} days after that are fresh".replace(",", "{,}"))
    need("forecasts: fresh gain", f"it is ${change['from May 2021']['gain']:+.3f}$ on the fresh days, which moved copies "
         f"reach {pc(change['from May 2021']['p'])} of the time")
    smallest = min(v["p"] for t in ("change_ahead", "next_correlation") for k, v in tail["history from 2000"][t].items()
                   if k != "planted")
    need("forecasts: from 2000", f"the smallest $p$-value over both targets and periods is {num(smallest, 2)}")
    power = {t: {p["share"]: p["found"] for p in study[t]["planted"]} for t in ("change_ahead", "next_correlation")}
    need("power at 5%", f"detects it in {num(100 * power['change_ahead'][0.05], 1)}\\% of samples for the change in "
         f"correlation and in {pc(power['next_correlation'][0.05])} for next month's correlation")
    need("power at 2%", f"At 2\\% it does so in {pc(power['change_ahead'][0.02])} and {pc(power['next_correlation'][0.02])}")
    need("abstract: power", f"in at least {pc(min(power[t][0.05] for t in power), ROUND_FLOOR)} of samples")

    for what, text in checks:
        report(text in flat, f"printed: {what}")


def main():
    slow = "--slow" in sys.argv
    print("Simulations")
    rerun("persistence_check.py", [], ["random_walks.json"])
    if slow:
        rerun("persistence_check.py", ["--planted"], ["planted_source.json"])
    else:
        print("  skipped: the planted-source simulations (add --slow)")
    print("Market analyses")
    if (ROOT / "data" / "public" / "industries.csv").exists():
        rerun("tail_forecast.py", [], ["tail_forecast.json", "tail_features.csv"], tol=1e-4, fresh=["tail_features.csv"])
        rerun("july_check.py", [], ["july_check.json"], tol=1e-4)
    else:
        print("  skipped: the tail-state forecasts and the July comparison (python data/fetch_public.py)")
    if (ROOT / "data" / "prices" / "panel.csv").exists():
        rerun("layer_test.py", [], ["layer_test.json", "layer_windows.csv"], tol=1e-4)
    else:
        print("  skipped: the detector on real markets (python data/fetch_prices.py --out data/prices)")
    print("Numbers printed in the paper")
    printed_numbers()
    print("Figures and tables")
    tables = sorted((ROOT / "paper" / "tables").glob("*.tex"))
    before = {p: p.read_bytes() for p in tables}
    fig = subprocess.run([sys.executable, str(ROOT / "plots.py")], cwd=ROOT, env=ENV, capture_output=True, text=True,
                         errors="replace")
    report(fig.returncode == 0, "plots.py draws every figure",
           (fig.stderr.strip().splitlines() or [""])[-1][:150] if fig.returncode else "")
    for p in tables:
        report(p.read_bytes().replace(b"\r\n", b"\n") == before[p].replace(b"\r\n", b"\n"),
               f"paper/tables/{p.name} is unchanged")
    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
