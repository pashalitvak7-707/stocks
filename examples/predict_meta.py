"""Forecast META (Meta Platforms, Inc.) for the next N trading days with Kronos.

Usage:
    python examples/predict_meta.py                 # 30-day forecast, Kronos-small
    python examples/predict_meta.py --pred-len 30 --lookback 400 --model small

Requirements (beyond requirements.txt):
    pip install yfinance      # for live price download (optional if --csv given)

Network access:
    - Pretrained weights download from Hugging Face (huggingface.co).
    - Live OHLCV is pulled from Yahoo Finance via yfinance.
    Both must be reachable. If they are blocked, pass a local CSV with
    --csv PATH (columns: timestamps,open,high,low,close,volume[,amount]).
"""

import argparse
import sys
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Kronos, KronosTokenizer, KronosPredictor

MODEL_IDS = {
    "mini": ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini", 2048),
    "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small", 512),
    "base": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base", 512),
}


def load_meta_data(csv_path=None, period="3y"):
    """Return a DataFrame with columns: timestamps, open, high, low, close, volume."""
    if csv_path:
        df = pd.read_csv(csv_path)
        df["timestamps"] = pd.to_datetime(df["timestamps"])
        return df.sort_values("timestamps").reset_index(drop=True)

    import yfinance as yf

    raw = yf.download("META", period=period, interval="1d", auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("No data returned for META from Yahoo Finance.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index().rename(
        columns={
            "Date": "timestamps",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    return df[["timestamps", "open", "high", "low", "close", "volume"]]


def future_trading_days(last_date, n):
    """n future US business days (NYSE holidays not excluded — close enough for a forecast horizon)."""
    return pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n)


def main():
    ap = argparse.ArgumentParser(description="Forecast META with Kronos.")
    ap.add_argument("--pred-len", type=int, default=30, help="trading days to forecast")
    ap.add_argument("--lookback", type=int, default=400, help="historical days fed to the model")
    ap.add_argument("--model", choices=MODEL_IDS, default="small")
    ap.add_argument("--csv", default=None, help="local OHLCV CSV instead of Yahoo download")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0")
    ap.add_argument("--T", type=float, default=1.0, help="sampling temperature")
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--sample-count", type=int, default=1)
    ap.add_argument("--out", default="examples/meta_forecast", help="output prefix")
    args = ap.parse_args()

    tok_id, model_id, max_ctx = MODEL_IDS[args.model]

    print(f"Loading {model_id} (+ {tok_id}) ...")
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=max_ctx)

    print("Fetching META data ...")
    df = load_meta_data(csv_path=args.csv)
    lookback = min(args.lookback, max_ctx, len(df))
    hist = df.iloc[-lookback:].reset_index(drop=True)

    x_df = hist[["open", "high", "low", "close", "volume"]]
    x_timestamp = hist["timestamps"]
    y_timestamp = pd.Series(future_trading_days(hist["timestamps"].iloc[-1], args.pred_len))

    print(f"History: {hist['timestamps'].iloc[0].date()} → {hist['timestamps'].iloc[-1].date()} "
          f"({lookback} days). Forecasting {args.pred_len} trading days.")

    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=args.pred_len,
        T=args.T,
        top_p=args.top_p,
        sample_count=args.sample_count,
        verbose=True,
    )
    pred_df.index = y_timestamp.values

    csv_out = f"{args.out}.csv"
    pred_df.to_csv(csv_out)
    print(f"\nForecast (first rows):\n{pred_df.head(10)}")
    print(f"\nSaved forecast to {csv_out}")

    # Plot last 120 days of history + forecast
    fig, ax = plt.subplots(figsize=(11, 5))
    tail = hist.iloc[-120:]
    ax.plot(tail["timestamps"], tail["close"], label="History", color="#1f77b4")
    ax.plot(pred_df.index, pred_df["close"], label="Kronos forecast", color="#d62728")
    ax.axvline(hist["timestamps"].iloc[-1], color="gray", ls="--", lw=1)
    ax.set_title(f"META {args.pred_len}-day close forecast ({args.model})")
    ax.set_ylabel("Close (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png_out = f"{args.out}.png"
    fig.savefig(png_out, dpi=130)
    print(f"Saved chart to {png_out}")


if __name__ == "__main__":
    main()
