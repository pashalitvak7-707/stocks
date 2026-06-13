# stocks

## META 30-day price forecast

`predict.py` forecasts a stock price 30 trading days ahead using a Monte
Carlo Geometric Brownian Motion (GBM) model. It pulls ~2 years of daily
adjusted closes via yfinance, estimates drift and volatility from log-returns,
and simulates 20,000 future paths to produce a median forecast with
probabilistic confidence bands.

### Usage

```bash
pip install yfinance pandas numpy matplotlib
python predict.py META 30   # TICKER HORIZON_DAYS (defaults: META 30)
```

Outputs `<TICKER>_forecast.csv` (per-day percentiles) and
`<TICKER>_forecast.png` (history + forecast fan chart).

### Note

A GBM model assumes returns are random with constant drift/volatility, so the
median path is roughly flat and the value is in the *probability bands*, not a
point prediction. This is an educational tool, not investment advice.
