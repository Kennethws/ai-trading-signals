"""Add SIGNUM's latest closed candles to a snapshot CSV, so the signal runs on fresh data.

    python3 tools/merge_signum.py data/BINANCE_BTCUSDT_1D.csv /tmp/signum_btc.json /tmp/BTCUSDT_1D.csv

The JSON is SIGNUM get-strategy-data's answer (or just its candleData list) for chart BINANCE:<COIN>/USDT, 1D.
Its candles extend the snapshot; a candle both have must match exactly
(both hold closed candles only, and a closed candle never changes). Exits non-zero (and writes nothing) if the result has a gap.
"""
import csv, json, sys
from datetime import datetime, timezone

snap, signum, out = sys.argv[1:4]
rows = {}
with open(snap) as f:
    for r in csv.DictReader(f):
        rows[int(r["time"])] = [r["open"], r["high"], r["low"], r["close"], r["volume"]]
data = json.load(open(signum))
candles = data["candleData"] if isinstance(data, dict) else data
if isinstance(data, dict) and data.get("stale"):
    sys.exit("SIGNUM data is stale")
for c in candles:
    t = int(datetime.fromisoformat(c["datetime"].replace("Z", "+00:00")).timestamp())
    new = [c["open"], c["high"], c["low"], c["close"]]
    if t in rows and any(abs(float(a) - float(b)) > 1e-9 * max(1.0, abs(float(b))) for a, b in zip(rows[t][:4], new)):
        sys.exit(f"SIGNUM candle {c['datetime']} differs from the snapshot: {new} vs {rows[t][:4]}")
    rows[t] = [c["open"], c["high"], c["low"], c["close"], c["volume"]]
times = sorted(rows)
gaps = [datetime.fromtimestamp(b, timezone.utc).date() for a, b in zip(times, times[1:]) if b - a != 86400]
if gaps:
    sys.exit(f"gap in candles before {gaps}: the snapshot is too old, SIGNUM only gives the last 3 days")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time", "open", "high", "low", "close", "volume"])
    for t in times:
        w.writerow([t, *rows[t]])
for c in sorted(candles, key=lambda c: c["datetime"]):
    print("SIGNUM", c["datetime"][:10], "O", c["open"], "H", c["high"], "L", c["low"], "C", c["close"])
print(f"{len(times)} candles, last open {datetime.fromtimestamp(times[-1], timezone.utc).date()}, {len(candles)} from SIGNUM")
