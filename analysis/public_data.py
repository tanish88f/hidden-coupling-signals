"""Read the public files written by data/fetch_public.py."""
import pathlib

import pandas as pd

DATA = pathlib.Path(__file__).parents[1] / "data" / "public"


def industries(start="1990-01-01"):
    """Daily value-weighted returns of 30 U.S. industries, as decimals."""
    lines = (DATA / "industries.csv").read_text().splitlines()
    top = next(i for i, l in enumerate(lines) if l.startswith(",Food"))
    end = next(i for i in range(top + 1, len(lines)) if not lines[i][:8].isdigit())
    rows = [l.split(",") for l in lines[top + 1:end]]
    r = pd.DataFrame([[float(v) for v in row[1:]] for row in rows], index=pd.to_datetime([row[0] for row in rows]),
                     columns=[c.strip() for c in lines[top].split(",")[1:]])
    return r.where(r > -99).loc[start:].ffill(limit=2).fillna(0.0) / 100


def markets():
    """Yield curve slope, credit spread and VIX."""
    s = {n: pd.read_csv(DATA / f"{n}.csv", index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
         for n in ("DGS10", "DGS1", "DAAA", "DBAA", "VIXCLS")}
    s = pd.DataFrame(s).sort_index().ffill(limit=3)
    out = pd.DataFrame({"term": s.DGS10 - s.DGS1, "credit": s.DBAA - s.DAAA, "vix": s.VIXCLS})
    return out.join(out.diff().add_prefix("d_"))
