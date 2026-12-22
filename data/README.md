# Data

The sources' terms do not allow redistribution, so the data are not here.

```bash
pip install yfinance
python data/fetch_prices.py --out data/prices     # daily fund prices and volatility indices from Yahoo Finance
python data/fetch_public.py                       # 30 industry returns from Kenneth French's library, yields and VIX from FRED
```

- `fetch_prices.py` keeps each series that covers at least 95% of the period. My download on 10 June 2026 kept 25: 13
  equity funds, 4 corporate bond funds, 4 Treasury funds and 4 volatility indices.
- `fetch_public.py` was last run on 22 December 2026. Industry returns then ended on 30 October 2026.

Later downloads can differ slightly, because prices are adjusted for dividends and the French library is revised.
