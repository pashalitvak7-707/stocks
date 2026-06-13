# stocks

This repository vendors [**Kronos**](https://github.com/shiyu-coder/Kronos) — the
first open-source foundation model for financial candlesticks (K-lines), trained
on data from over 45 global exchanges. It forecasts OHLCV market data using a
two-stage tokenizer + autoregressive Transformer framework.

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

For fine-tuning with Qlib data, also install:

```bash
pip install pyqlib
```

## Quick start

```python
from model import Kronos, KronosTokenizer, KronosPredictor

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
predictor = KronosPredictor(model, tokenizer, max_context=512)

pred_df = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=y_timestamp,
    pred_len=120,
)
```

See `examples/` for runnable scripts (single-symbol prediction, batch prediction,
backtesting, CN-market day prediction) and `webui/` for the browser-based demo.

## Available models

| Model        | Params  | Hugging Face                      |
| ------------ | ------- | --------------------------------- |
| Kronos-mini  | 4.1M    | `NeoQuasar/Kronos-mini`           |
| Kronos-small | 24.7M   | `NeoQuasar/Kronos-small`          |
| Kronos-base  | 102.3M  | `NeoQuasar/Kronos-base`           |

Tokenizers: `NeoQuasar/Kronos-Tokenizer-2k`, `NeoQuasar/Kronos-Tokenizer-base`.

## Layout

- `model/` — Kronos model, tokenizer, and predictor implementation
- `examples/` — prediction and backtest example scripts
- `finetune/`, `finetune_csv/` — fine-tuning pipelines
- `webui/` — web UI demo
- `tests/` — tests

Kronos is MIT licensed; see `LICENSE`.
