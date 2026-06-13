"""
30-day stock price forecast using a Monte Carlo Geometric Brownian Motion model.

Stock prices are commonly modeled as Geometric Brownian Motion (GBM):

    dS = mu * S dt + sigma * S dW

We estimate the daily drift (mu) and volatility (sigma) from historical
log-returns, then simulate many possible future paths. The median of the
simulated paths is the central forecast, and the percentile bands give a
probabilistic confidence interval.

Usage:
    python predict.py [TICKER] [HORIZON_DAYS]

Defaults: TICKER=META, HORIZON_DAYS=30
"""

import sys
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRADING_DAYS_PER_YEAR = 252


def fetch_history(ticker: str, period: str = "2y") -> pd.Series:
    """Download adjusted daily closing prices."""
    df = yf.download(
        ticker, period=period, interval="1d", auto_adjust=True, progress=False
    )
    if df.empty:
        raise SystemExit(f"No data returned for {ticker!r}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # multi-index columns when 1 ticker
        close = close.iloc[:, 0]
    return close.dropna()


def estimate_params(prices: pd.Series):
    """Estimate daily drift and volatility from historical log-returns."""
    log_ret = np.log(prices / prices.shift(1)).dropna()
    mu = float(log_ret.mean())
    sigma = float(log_ret.std())
    return mu, sigma, log_ret


def simulate_gbm(s0, mu, sigma, horizon, n_sims=20000, seed=42):
    """Simulate n_sims GBM price paths over `horizon` trading days."""
    rng = np.random.default_rng(seed)
    # Daily log-return drift adjusted for variance (Ito correction)
    drift = mu - 0.5 * sigma**2
    shocks = rng.normal(drift, sigma, size=(n_sims, horizon))
    log_paths = np.cumsum(shocks, axis=1)
    paths = s0 * np.exp(log_paths)
    return paths  # shape: (n_sims, horizon)


def business_days(start: pd.Timestamp, horizon: int):
    """Return the next `horizon` business days after `start`."""
    return pd.bdate_range(start=start + pd.Timedelta(days=1), periods=horizon)


def main():
    ticker = sys.argv[1].upper() if len(sys.argv) > 1 else "META"
    horizon = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    prices = fetch_history(ticker)
    s0 = float(prices.iloc[-1])
    last_date = prices.index[-1]
    mu, sigma, _ = estimate_params(prices)

    ann_return = mu * TRADING_DAYS_PER_YEAR
    ann_vol = sigma * np.sqrt(TRADING_DAYS_PER_YEAR)

    paths = simulate_gbm(s0, mu, sigma, horizon)
    future = business_days(last_date, horizon)

    p5 = np.percentile(paths, 5, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p50 = np.percentile(paths, 50, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    p95 = np.percentile(paths, 95, axis=0)
    expected = paths.mean(axis=0)

    forecast = pd.DataFrame(
        {
            "date": future,
            "p5": p5,
            "p25": p25,
            "median": p50,
            "expected": expected,
            "p75": p75,
            "p95": p95,
        }
    ).set_index("date")

    # ---- Report -------------------------------------------------------------
    print(f"\n=== {ticker} 30-day forecast (Monte Carlo GBM) ===")
    print(f"Last close ({last_date.date()}): ${s0:,.2f}")
    print(f"Hist. daily drift:  {mu*100:+.3f}%   volatility: {sigma*100:.3f}%")
    print(f"Annualized return:  {ann_return*100:+.1f}%   volatility: {ann_vol*100:.1f}%")
    print(f"Simulations: 20,000 paths over {horizon} trading days\n")

    end = forecast.iloc[-1]
    horizon_date = future[-1].date()
    print(f"Projected price on {horizon_date} (last trading day in horizon):")
    print(f"  Median (most likely): ${end['median']:,.2f}  "
          f"({(end['median']/s0-1)*100:+.1f}%)")
    print(f"  Expected (mean):      ${end['expected']:,.2f}  "
          f"({(end['expected']/s0-1)*100:+.1f}%)")
    print(f"  80% range:            ${end['p25']:,.2f}  ...  ${end['p75']:,.2f}")
    print(f"  90% range:            ${end['p5']:,.2f}  ...  ${end['p95']:,.2f}")

    prob_up = float((paths[:, -1] > s0).mean())
    print(f"  Probability of being above ${s0:,.2f}: {prob_up*100:.1f}%\n")

    # Weekly checkpoints
    print("Weekly checkpoints (median / 90% band):")
    for d in range(4, horizon, 5):
        if d < len(forecast):
            row = forecast.iloc[d]
            print(f"  {forecast.index[d].date()}: "
                  f"${row['median']:,.2f}  "
                  f"[${row['p5']:,.2f} - ${row['p95']:,.2f}]")

    forecast.round(2).to_csv(f"{ticker}_forecast.csv")
    print(f"\nSaved -> {ticker}_forecast.csv")

    # ---- Chart --------------------------------------------------------------
    hist_tail = prices.iloc[-90:]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(hist_tail.index, hist_tail.values, color="#1f3b73",
            label="History (90d)", lw=1.6)
    ax.plot(forecast.index, forecast["median"], color="#d6336c",
            label="Median forecast", lw=1.8)
    ax.fill_between(forecast.index, forecast["p5"], forecast["p95"],
                    color="#d6336c", alpha=0.12, label="90% interval")
    ax.fill_between(forecast.index, forecast["p25"], forecast["p75"],
                    color="#d6336c", alpha=0.22, label="50% interval")
    ax.axhline(s0, color="gray", ls="--", lw=0.8, alpha=0.7)
    ax.set_title(f"{ticker} — {horizon}-Day Forecast (Monte Carlo GBM, 20k paths)")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    out = f"{ticker}_forecast.png"
    fig.savefig(out, dpi=130)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
