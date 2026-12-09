"""Save Binance spot daily candles as CSV (time,open,high,low,close,volume) for the signal scripts' --csv.

Run by .github/workflows/daily-data.yml: Claude's personal scheduled tasks cannot reach Binance,
but they can git pull this repo.
"""
import csv, sys, time
from pathlib import Path
import requests

API = "https://data-api.binance.vision/api/v3/klines"
START_MS = 1502928000000  # 2017-08-17, as HISTORY_START in the signal scripts


def fetch(symbol):
    rows, since = [], START_MS
    while True:
        for attempt in range(5):
            try:
                r = requests.get(API, params={"symbol": symbol, "interval": "1d", "startTime": since, "limit": 1000}, timeout=30)
                r.raise_for_status()
                chunk = r.json()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        rows += chunk
        if len(chunk) < 1000:
            return rows
        since = chunk[-1][0] + 86_400_000


def main(out_dir="data"):
    for sym in ["BTCUSDT", "DOGEUSDT", "SOLUSDT"]:
        now_ms = time.time() * 1000
        rows = [k for k in fetch(sym) if k[6] < now_ms]  # closed candles only: they never change
        with open(Path(out_dir) / f"BINANCE_{sym}_1D.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "open", "high", "low", "close", "volume"])
            for k in rows:
                w.writerow([k[0] // 1000, k[1], k[2], k[3], k[4], k[5]])
        print(sym, len(rows), "candles, last open", time.strftime("%Y-%m-%d", time.gmtime(rows[-1][0] / 1000)))


if __name__ == "__main__":
    main(*sys.argv[1:])
