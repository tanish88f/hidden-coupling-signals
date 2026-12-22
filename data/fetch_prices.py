"""Download the daily panel used by analysis/layer_test.py from Yahoo Finance.

It writes panel.csv (one column per series, named by market: E equities, C credit, R interest rates, V volatility),
columns.json, controls.csv and data_quality_report.json. Funds enter as log returns and volatility indices as daily changes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Instrument:
    ticker: str
    column: str
    layer: str
    transform: str  # "log_return" or "level_change"
    description: str
    control_name: str | None = None


PUBLIC_PROXY_V1: list[Instrument] = [
    # Equities: broad + sector ETFs, all transformed as log returns.
    Instrument("SPY", "E_SPY", "E", "log_return", "S&P 500 ETF"),
    Instrument("QQQ", "E_QQQ", "E", "log_return", "Nasdaq-100 ETF"),
    Instrument("IWM", "E_IWM", "E", "log_return", "Russell 2000 ETF"),
    Instrument("DIA", "E_DIA", "E", "log_return", "Dow Jones Industrial Average ETF"),
    Instrument("XLK", "E_XLK", "E", "log_return", "Technology sector ETF"),
    Instrument("XLF", "E_XLF", "E", "log_return", "Financials sector ETF"),
    Instrument("XLE", "E_XLE", "E", "log_return", "Energy sector ETF"),
    Instrument("XLV", "E_XLV", "E", "log_return", "Health care sector ETF"),
    Instrument("XLY", "E_XLY", "E", "log_return", "Consumer discretionary sector ETF"),
    Instrument("XLP", "E_XLP", "E", "log_return", "Consumer staples sector ETF"),
    Instrument("XLI", "E_XLI", "E", "log_return", "Industrials sector ETF"),
    Instrument("XLU", "E_XLU", "E", "log_return", "Utilities sector ETF"),
    Instrument("XLB", "E_XLB", "E", "log_return", "Materials sector ETF"),

    # Credit: ETF proxies. These are not spread changes; they are tradable proxy returns.
    # The first three are canonical public proxies. The additional corporate-credit
    # ETFs are deterministic fallbacks because Yahoo/yfinance availability varies by
    # machine/session and some series have later inceptions. The coverage gate and
    # adaptive common-start rule decide which are retained; no result-dependent tuning.
    Instrument("LQD", "C_LQD", "C", "log_return", "Investment-grade corporate bond ETF"),
    Instrument("HYG", "C_HYG", "C", "log_return", "High-yield corporate bond ETF"),
    Instrument("JNK", "C_JNK", "C", "log_return", "High-yield corporate bond ETF; may fail 2007 coverage"),
    Instrument("PHB", "C_PHB", "C", "log_return", "High-yield corporate bond ETF fallback"),
    Instrument("CSJ", "C_CSJ", "C", "log_return", "1-3Y credit bond ETF fallback"),
    Instrument("IGSB", "C_IGSB", "C", "log_return", "1-5Y investment-grade corporate bond ETF fallback"),
    Instrument("IGIB", "C_IGIB", "C", "log_return", "5-10Y investment-grade corporate bond ETF fallback"),
    Instrument("VCIT", "C_VCIT", "C", "log_return", "Intermediate-term corporate bond ETF fallback; later inception"),
    Instrument("VCSH", "C_VCSH", "C", "log_return", "Short-term corporate bond ETF fallback; later inception"),
    Instrument("SHYG", "C_SHYG", "C", "log_return", "Short-term high-yield corporate bond ETF fallback; later inception"),
    Instrument("SJNK", "C_SJNK", "C", "log_return", "Short-term high-yield corporate bond ETF fallback; later inception"),

    # Rates: Treasury ETF proxy returns. Institutional replay should use yield changes.
    Instrument("SHY", "R_SHY", "R", "log_return", "1-3Y Treasury ETF"),
    Instrument("IEF", "R_IEF", "R", "log_return", "7-10Y Treasury ETF"),
    Instrument("TLT", "R_TLT", "R", "log_return", "20+Y Treasury ETF"),
    Instrument("IEI", "R_IEI", "R", "log_return", "3-7Y Treasury ETF; may fail early coverage"),

    # Volatility/options layer: level changes, not returns.
    Instrument("^VIX", "V_VIX", "V", "level_change", "Cboe VIX index", control_name="VIX_LEVEL"),
    Instrument("^VVIX", "V_VVIX", "V", "level_change", "Cboe VVIX index"),
    Instrument("^VIX3M", "V_VIX3M", "V", "level_change", "Cboe 3-month VIX index"),
    Instrument("^VXN", "V_VXN", "V", "level_change", "Nasdaq-100 volatility index"),

    # Optional MOVE level if Yahoo exposes it in the user's environment. Kept as control
    # only if it downloads with enough coverage; it is also added to V as a level change.
    Instrument("^MOVE", "V_MOVE", "V", "level_change", "ICE/BofA MOVE index if available", control_name="MOVE_LEVEL"),
]

MIN_LAYER_SERIES_DEFAULT = {"E": 6, "C": 2, "R": 3, "V": 2}
LAYERS = ("E", "C", "R", "V")
W_PRIMARY_MIN_ROWS = 252 + 60


def _import_yfinance():
    try:
        import yfinance as yf  # type: ignore
        return yf
    except Exception as exc:  # pragma: no cover - only hit on user machine without yfinance
        raise SystemExit(
            "Could not import yfinance. Install dependencies first:\n"
            "    python -m pip install -r requirements.txt\n"
            "or:\n"
            "    python -m pip install yfinance pandas numpy matplotlib\n"
            f"\nOriginal error: {exc}"
        )


def _chunks(xs: list[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(xs), n):
        yield xs[i:i+n]


def _extract_close(downloaded: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Return a close/adjusted-close table with columns exactly equal to tickers."""
    if downloaded is None or downloaded.empty:
        return pd.DataFrame(columns=tickers)

    if isinstance(downloaded.columns, pd.MultiIndex):
        names = downloaded.columns.names
        lvl0 = list(downloaded.columns.get_level_values(0).unique())
        lvl1 = list(downloaded.columns.get_level_values(1).unique())

        # group_by='ticker' normally gives top-level tickers, second-level fields.
        if any(t in lvl0 for t in tickers):
            out = {}
            for t in tickers:
                if t not in downloaded.columns.get_level_values(0):
                    continue
                sub = downloaded[t]
                field = "Close" if "Close" in sub.columns else "Adj Close" if "Adj Close" in sub.columns else None
                if field:
                    out[t] = sub[field]
            return pd.DataFrame(out)

        # group_by='column' fallback: fields top-level, tickers second-level.
        field = "Close" if "Close" in lvl0 else "Adj Close" if "Adj Close" in lvl0 else None
        if field is not None:
            sub = downloaded[field]
            return sub[[t for t in tickers if t in sub.columns]].copy()

        raise ValueError(f"Could not identify Close field in downloaded MultiIndex columns: {names}")

    # Single ticker fallback.
    field = "Close" if "Close" in downloaded.columns else "Adj Close" if "Adj Close" in downloaded.columns else None
    if field is None:
        return pd.DataFrame(columns=tickers)
    if len(tickers) != 1:
        # Unexpected flat frame for multiple tickers; preserve whatever exists.
        return downloaded[[field]].rename(columns={field: tickers[0]})
    return downloaded[[field]].rename(columns={field: tickers[0]})


def download_close_table(
    instruments: list[Instrument],
    start: str,
    end: str,
    chunk_size: int = 1,
    sleep_seconds: float = 1.0,
    timeout: int = 30,
    repair: bool = False,
) -> pd.DataFrame:
    """Download adjusted close/level data from yfinance, chunked to reduce rate-limit pain."""
    yf = _import_yfinance()
    if repair and importlib.util.find_spec("scipy") is None:
        raise RuntimeError(
            "yfinance repair=True requires SciPy in this environment, but scipy is not installed.\n"
            "Fix either by installing dependencies:\n"
            "    python -m pip install -r requirements.txt\n"
            "or by running without repair mode, which is now the default."
        )

    tickers = [x.ticker for x in instruments]
    frames = []
    failures: dict[str, str] = {}
    empty_downloads: dict[str, str] = {}

    for chunk in _chunks(tickers, chunk_size):
        try:
            raw = yf.download(
                tickers=chunk,
                start=start,
                end=end,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                actions=False,
                repair=repair,
                keepna=True,
                progress=False,
                threads=True,
                timeout=timeout,
            )
            close = _extract_close(raw, chunk)
            if close.empty or close.dropna(how="all").empty:
                for t in chunk:
                    empty_downloads[t] = "empty_close_frame_from_chunk_download"
            else:
                frames.append(close)
        except Exception as exc:
            # Fallback: retry tickers one-by-one so one bad symbol does not poison the panel.
            for t in chunk:
                try:
                    raw = yf.download(
                        tickers=t,
                        start=start,
                        end=end,
                        interval="1d",
                        group_by="ticker",
                        auto_adjust=True,
                        actions=False,
                        repair=repair,
                        keepna=True,
                        progress=False,
                        threads=False,
                        timeout=timeout,
                    )
                    close = _extract_close(raw, [t])
                    if close.empty or close.dropna(how="all").empty:
                        empty_downloads[t] = "empty_close_frame_from_single_ticker_download"
                    else:
                        frames.append(close)
                except Exception as single_exc:
                    failures[t] = str(single_exc)
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if not frames:
        detail = failures or empty_downloads or {"unknown": "no non-empty close frames returned"}
        first_items = dict(list(detail.items())[:8])
        raise RuntimeError(
            "No usable yfinance close data downloaded. The panel cannot be built.\n"
            f"First failures/empty downloads: {first_items}\n"
            "Most common fixes:\n"
            "  1) run: python -m pip install -r requirements.txt\n"
            "  2) make sure the virtualenv used to run Python is the same one where dependencies were installed\n"
            "  3) retry with a smaller chunk size: --chunk-size 1 --sleep 1\n"
            "  4) if using --repair, install scipy or remove --repair"
        )

    close_all = pd.concat(frames, axis=1)
    close_all = close_all.loc[:, ~close_all.columns.duplicated()].sort_index()
    if close_all.empty or close_all.dropna(how="all").empty:
        detail = failures or empty_downloads or {"unknown": "all close values were missing"}
        first_items = dict(list(detail.items())[:8])
        raise RuntimeError(
            "yfinance returned frames, but all close values were empty/missing.\n"
            f"First failures/empty downloads: {first_items}\n"
            "Retry with --chunk-size 1 --sleep 1, or verify internet/Yahoo access."
        )
    close_all.attrs["download_failures"] = failures
    close_all.attrs["empty_downloads"] = empty_downloads
    return close_all


def _safe_log_return(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    x = x.where(x > 0)
    return np.log(x).diff()


def _level_change(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.diff()


def transform_close_table(close: pd.DataFrame, instruments: list[Instrument]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create transformed panel and optional controls from raw close/level table."""
    panel_parts = {}
    controls = {}
    ticker_to_inst = {x.ticker: x for x in instruments}
    transform_errors = {}

    for t, inst in ticker_to_inst.items():
        if t not in close.columns:
            transform_errors[inst.column] = "ticker_missing_from_download"
            continue
        try:
            if inst.transform == "log_return":
                panel_parts[inst.column] = _safe_log_return(close[t])
            elif inst.transform == "level_change":
                panel_parts[inst.column] = _level_change(close[t])
            else:
                raise ValueError(f"Unknown transform: {inst.transform}")
            if inst.control_name:
                controls[inst.control_name] = pd.to_numeric(close[t], errors="coerce")
        except Exception as exc:
            transform_errors[inst.column] = str(exc)

    panel = pd.DataFrame(panel_parts).sort_index()
    controls_df = pd.DataFrame(controls).sort_index()

    # Synthetic public-proxy credit control: HYG/LQD relative level, if both exist.
    if "HYG" in close.columns and "LQD" in close.columns:
        hyg = pd.to_numeric(close["HYG"], errors="coerce")
        lqd = pd.to_numeric(close["LQD"], errors="coerce")
        controls_df["CREDIT_LEVEL"] = np.log(hyg.where(hyg > 0) / lqd.where(lqd > 0))

    meta = {"transform_errors": transform_errors}
    return panel, controls_df, meta


def _layer_counts_for_columns(columns: list[str], col_to_inst: dict[str, Instrument]) -> dict[str, int]:
    return {L: sum(1 for c in columns if c in col_to_inst and col_to_inst[c].layer == L) for L in LAYERS}


def _choose_adaptive_common_start(
    panel: pd.DataFrame,
    col_to_inst: dict[str, Instrument],
    min_coverage: float,
    min_layer_series: dict[str, int],
) -> tuple[pd.Timestamp, list[str], dict[str, int], dict[str, float]]:
    """Choose the earliest sample start that preserves the required layer breadth.

    This is needed for public proxies because some scientifically useful instruments
    such as HYG/JNK do not exist at the requested start date. Penalizing them over
    the entire 2007-present requested range makes the credit layer look artificially
    too thin. The frozen statistic is unchanged; this only defines the clean public
    yfinance sample before the harness is invoked.
    """
    if panel.empty:
        raise ValueError("Cannot choose adaptive start for an empty panel.")

    # Try all dates on which at least one transformed series begins. This is small
    # enough for a transparent brute-force pass and avoids fragile ticker-specific hacks.
    candidate_dates = sorted({idx for c in panel.columns for idx in panel.index[panel[c].notna()]})
    if not candidate_dates:
        raise ValueError("No non-missing transformed observations exist for any yfinance proxy.")

    best_debug: dict[str, object] = {}
    for d in candidate_dates:
        sub = panel.loc[d:]
        if len(sub) < W_PRIMARY_MIN_ROWS:
            break
        cov = sub.notna().mean()
        keep_cols = [c for c in panel.columns if float(cov.get(c, 0.0)) >= min_coverage]
        counts = _layer_counts_for_columns(keep_cols, col_to_inst)
        if all(counts.get(L, 0) >= m for L, m in min_layer_series.items()):
            return pd.Timestamp(d), keep_cols, counts, {k: float(v) for k, v in cov.to_dict().items()}
        best_debug[str(pd.Timestamp(d).date())] = {"counts": counts, "n_keep": len(keep_cols)}

    # No date satisfies the full requirement; report counts at the latest viable date.
    last = candidate_dates[-1]
    sub = panel.loc[last:]
    cov = sub.notna().mean() if len(sub) else panel.notna().mean()
    keep_cols = [c for c in panel.columns if float(cov.get(c, 0.0)) >= min_coverage]
    counts = _layer_counts_for_columns(keep_cols, col_to_inst)
    raise ValueError(
        "Public-proxy panel is too thin even after adaptive common-start search. "
        f"Latest-tested layer counts={counts}, required={min_layer_series}.\n"
        "This usually means Yahoo did not return enough valid proxies for one layer. "
        "Retry with --chunk-size 1 --sleep 1, or add better local data for the thin layer."
    )


def clean_and_validate_panel(
    panel: pd.DataFrame,
    controls: pd.DataFrame,
    instruments: list[Instrument],
    start: str,
    end: str,
    min_coverage: float,
    min_layer_series: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str], dict]:
    """Apply public-proxy hygiene before handing off to the frozen harness.

    The important yfinance-specific rule is adaptive common-start selection. We do
    not weaken the layer-count guard, and nothing in the analysis changes.
    We simply crop the public-proxy sample to the earliest date at which enough
    E/C/R/V proxies have valid coverage. This prevents a late-inception credit ETF
    from being discarded merely because the user requested a pre-inception start.
    """
    if panel.empty:
        raise ValueError(
            "Transformed panel is empty because no ticker produced a usable transformed series. "
            "This is usually an upstream download/dependency issue, not a result. "
            "Run `python -m pip install -r requirements.txt`; then retry with `--chunk-size 1 --sleep 1`."
        )

    # Align to business days, ffill at most one business day, then choose the
    # earliest valid common sample start that preserves the required layer breadth.
    bidx = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1))
    panel = panel.reindex(bidx).ffill(limit=1)
    controls = controls.reindex(bidx).ffill(limit=1) if not controls.empty else controls

    col_to_inst = {x.column: x for x in instruments}
    requested_coverage = panel.notna().mean().to_dict()

    adaptive_start, keep_cols, layer_counts, adaptive_coverage = _choose_adaptive_common_start(
        panel=panel,
        col_to_inst=col_to_inst,
        min_coverage=min_coverage,
        min_layer_series=min_layer_series,
    )

    panel = panel.loc[adaptive_start:, keep_cols]
    controls = controls.loc[adaptive_start:] if not controls.empty else controls

    dropped_low_coverage = {
        c: float(adaptive_coverage.get(c, 0.0))
        for c in panel.columns.tolist() + [c for c in requested_coverage if c not in keep_cols]
        if c not in keep_cols
    }
    # More explicit: any transformed column not retained, with both requested-window
    # and adaptive-window coverage for audit.
    dropped_low_coverage = {
        c: {
            "requested_window": round(float(requested_coverage.get(c, 0.0)), 4),
            "adaptive_window": round(float(adaptive_coverage.get(c, 0.0)), 4),
        }
        for c in panel.columns.union(pd.Index(requested_coverage.keys()))
        if c not in keep_cols
    }

    col2layer = {c: col_to_inst[c].layer for c in panel.columns if c in col_to_inst}
    layer_counts = {L: sum(1 for c in panel.columns if col2layer.get(c) == L) for L in LAYERS}
    too_thin = {L: layer_counts.get(L, 0) for L, m in min_layer_series.items() if layer_counts.get(L, 0) < m}
    if too_thin:
        raise ValueError(
            "Public-proxy panel is too thin after adaptive common-start coverage filtering. "
            f"Layer counts={layer_counts}, required={min_layer_series}, too_thin={too_thin}.\n"
            "Retry with --chunk-size 1 --sleep 1, or add better local data for the thin layer."
        )

    # Final drop of rows with missing transformed values. Harness will repeat its own policy.
    before_rows = len(panel)
    panel = panel.dropna(axis=0, how="any")
    controls = controls.reindex(panel.index).ffill(limit=1) if not controls.empty else controls
    after_rows = len(panel)
    if after_rows < 252 + 60:
        raise ValueError(f"Panel too short after cleaning: {after_rows} rows.")

    # Drop controls that are mostly missing after aligning to the retained panel.
    control_coverage = controls.notna().mean().to_dict() if not controls.empty else {}
    if not controls.empty:
        controls = controls[[c for c in controls.columns if control_coverage.get(c, 0.0) >= min_coverage]]

    report = {
        "start_requested": start,
        "end_requested_exclusive": end,
        "adaptive_common_start_selected": str(adaptive_start.date()),
        "first_clean_date": str(panel.index.min().date()),
        "last_clean_date": str(panel.index.max().date()),
        "rows_before_final_dropna": int(before_rows),
        "rows_after_final_dropna": int(after_rows),
        "columns_kept": list(panel.columns),
        "layer_counts": layer_counts,
        "requested_window_coverage": {k: round(float(v), 4) for k, v in requested_coverage.items()},
        "adaptive_window_coverage": {k: round(float(v), 4) for k, v in adaptive_coverage.items()},
        "dropped_low_coverage": dropped_low_coverage,
        "controls_kept": list(controls.columns) if not controls.empty else [],
        "control_coverage": {k: round(float(v), 4) for k, v in control_coverage.items()},
        "min_coverage": min_coverage,
        "min_layer_series": min_layer_series,
        "note": (
            "This is a public yfinance proxy panel. Adaptive common-start selection was used so late-inception "
            "public proxies are not incorrectly penalized for dates before they existed. This is suitable for a "
            "first real-data mechanics/non-vacuousness run, not for a final institutional alpha claim."
        ),
    }
    return panel, controls, col2layer, report

def build_yfinance_panel(
    out_dir: str | Path,
    start: str = "2007-01-01",
    end: str = "2025-01-01",
    min_coverage: float = 0.95,
    chunk_size: int = 1,
    sleep_seconds: float = 1.0,
    timeout: int = 30,
    repair: bool = False,
) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    instruments = PUBLIC_PROXY_V1
    min_layer_series = dict(MIN_LAYER_SERIES_DEFAULT)

    close = download_close_table(
        instruments, start=start, end=end, chunk_size=chunk_size,
        sleep_seconds=sleep_seconds, timeout=timeout, repair=repair,
    )
    panel, controls, meta = transform_close_table(close, instruments)
    panel, controls, col2layer, report = clean_and_validate_panel(
        panel=panel,
        controls=controls,
        instruments=instruments,
        start=start,
        end=end,
        min_coverage=min_coverage,
        min_layer_series=min_layer_series,
    )

    failures = close.attrs.get("download_failures", {})
    empty_downloads = close.attrs.get("empty_downloads", {})
    report["download_failures"] = failures
    report["empty_downloads"] = empty_downloads
    report["yfinance_repair_mode"] = bool(repair)
    report.update(meta)
    report["instrument_dictionary"] = [x.__dict__ for x in instruments]

    panel.to_csv(out_path / "panel.csv", index_label="date")
    with open(out_path / "columns.json", "w", encoding="utf-8") as fh:
        json.dump(col2layer, fh, indent=2)
    if not controls.empty:
        controls.to_csv(out_path / "controls.csv", index_label="date")
    with open(out_path / "data_quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(json.dumps({
        "saved_to": str(out_path),
        "panel_shape": [int(panel.shape[0]), int(panel.shape[1])],
        "first_clean_date": report["first_clean_date"],
        "last_clean_date": report["last_clean_date"],
        "layer_counts": report["layer_counts"],
        "controls_kept": report["controls_kept"],
        "dropped_low_coverage": report["dropped_low_coverage"],
    }, indent=2))
    return report


def parse_args(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Download the daily panel from Yahoo Finance.")
    ap.add_argument("--out", default="data_yfinance", help="Output data directory.")
    ap.add_argument("--start", default="2007-01-01", help="Start date. Default chosen for HYG/VVIX/VIX3M proxy coverage.")
    ap.add_argument("--end", default="2025-01-01", help="End date, exclusive. 2025-01-01 includes 2024-12-31.")
    ap.add_argument("--min-coverage", type=float, default=0.95, help="Minimum post-transform coverage required per series.")
    ap.add_argument("--chunk-size", type=int, default=1, help="yfinance download chunk size. Default 1 is slow but robust under Yahoo/yfinance failures.")
    ap.add_argument("--sleep", type=float, default=1.0, help="Sleep seconds between chunks. Default 1.0 is robust under Yahoo/yfinance failures.")
    ap.add_argument("--timeout", type=int, default=30, help="yfinance request timeout seconds.")
    ap.add_argument("--repair", action="store_true", help="Use yfinance repair=True. Requires scipy; default is False for reproducibility and fewer dependencies.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    return build_yfinance_panel(
        out_dir=args.out,
        start=args.start,
        end=args.end,
        min_coverage=args.min_coverage,
        chunk_size=args.chunk_size,
        sleep_seconds=args.sleep,
        timeout=args.timeout,
        repair=args.repair,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
