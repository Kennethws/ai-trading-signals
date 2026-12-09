# ai-trading-signals

Read-only copy of the signal code used by the daily scheduled tasks (TKCross-BTC-v4, HullSuite-DOGE-v4, HullSuite-SOL-v4).
The tasks clone this repo because they cannot reach the private main repo. No holdings, ledger or credentials are kept here.

    pip install ccxt pandas numpy requests
    BINANCE_PUBLIC_API=https://data-api.binance.vision/api/v3 python3 strategies/live/tk_v4_btc_signal.py --json
    BINANCE_PUBLIC_API=https://data-api.binance.vision/api/v3 python3 strategies/live/hull_v4_signal.py --symbol DOGE/USDT --json

Source of truth is the private repo; when these files change there, copy them here.
