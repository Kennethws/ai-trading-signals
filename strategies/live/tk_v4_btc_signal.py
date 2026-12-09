"""
Live daily signal for TK Cross > EMA200 Strat 4 on BINANCE:BTCUSDT 1D.

Used by the TKCross-BTC-v4 scheduled task. Downloads the full daily history
from Binance's public API (ccxt), drops the still-open candle, validates the
data, and evaluates the strategy on the latest CLOSED candle with exactly the
same signal function the backtests use (tk_cross_ema200_v4_signals).

Output (--json): one JSON object with the indicator values, entry/exit flags,
the position the backtest model holds after that candle, and data checks.
The task trades on entry/exit only if checks.all_passed is true.

    python strategies/live/tk_v4_btc_signal.py --json
    python strategies/live/tk_v4_btc_signal.py --json --csv "data/BINANCE_BTCUSDT, 1D.csv"   # offline
    python strategies/live/tk_v4_btc_signal.py --json --asof 2024-08-05                         # replay a past day

Slippage: NOT simulated in the model position (engine default, 0).
"""

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "strategies"))

import numpy as np
import pandas as pd

from engine import BacktestConfig, run_backtest
from tk_cross_ema200_4 import tk_cross_ema200_v4_signals

SYMBOL = "BTC/USDT"
SOURCE = "BINANCE:BTCUSDT 1D (Binance public API via ccxt)"
PINE_FILE = ROOT / "strategies" / "tk_cross_ema200_4.pine"
HISTORY_START = "2017-08-17"   # Binance BTC/USDT listing — full history keeps EMA(200) identical to the backtest
MIN_BARS = 400                 # EMA(200) warmup + Ichimoku 52 + Chikou 26, with margin
GAP_CHECK_BARS = 400           # the most recent bars must be consecutive days
DEFAULT_PROXY = "http://127.0.0.1:7897"


def strategy_version():
    m = re.search(r'strategy\("([^"]+)"', PINE_FILE.read_text())
    return m.group(1) if m else None


def fetch_binance(retries=4):
    import ccxt
    ex = ccxt.binance({"enableRateLimit": True, "timeout": 30000,
                       "options": {"defaultType": "spot", "fetchMarkets": ["spot"]}})
    ex.https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or DEFAULT_PROXY
    if os.environ.get("BINANCE_PUBLIC_API"):  # cloud runs: Binance blocks cloud IPs, its market-data mirror does not
        ex.urls["api"]["public"] = os.environ["BINANCE_PUBLIC_API"]
    since = int(pd.Timestamp(HISTORY_START, tz="UTC").timestamp() * 1000)
    out = []
    while True:
        for attempt in range(retries):
            try:
                chunk = ex.fetch_ohlcv(SYMBOL, "1d", since=since, limit=1000)
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * (attempt + 1))
        if not chunk:
            break
        out.extend(c for c in chunk if not out or c[0] > out[-1][0])
        if len(chunk) < 1000:
            break
        since = chunk[-1][0] + 86_400_000
    df = pd.DataFrame(out, columns=["ms", "Open", "High", "Low", "Close", "Volume"])
    df.index = pd.to_datetime(df["ms"], unit="ms")
    return df.drop(columns="ms")


def load_csv(path):
    d = pd.read_csv(path)
    d.index = pd.to_datetime(d["time"], unit="s")
    return d.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})[["Open", "High", "Low", "Close"]]


def closed_only(df, now_utc):
    """Keep candles whose day has fully ended (open time + 1 day <= now)."""
    return df[df.index + pd.Timedelta(days=1) <= now_utc.replace(tzinfo=None)]


def evaluate(df_closed, now_utc):
    """Strategy flags on the latest closed candle + data checks + model position."""
    checks = {}
    checks["enough_history"] = len(df_closed) >= MIN_BARS
    recent = df_closed.index[-GAP_CHECK_BARS:]
    checks["no_missing_days"] = bool((pd.Series(recent).diff().dropna() == pd.Timedelta(days=1)).all())
    last = df_closed.index[-1]
    yesterday = (now_utc - timedelta(days=1)).date()
    checks["fresh_last_closed_is_yesterday_utc"] = last.date() == yesterday
    o, h, l, c = (df_closed[k].iloc[-1] for k in ["Open", "High", "Low", "Close"])
    checks["ohlc_sane"] = bool(min(o, h, l, c) > 0 and h >= max(o, c) and l <= min(o, c))

    sig = tk_cross_ema200_v4_signals(df_closed)
    row = sig.iloc[-1]
    close_26 = float(df_closed["Close"].iloc[-27]) if len(df_closed) > 27 else float("nan")
    vals = {"close": float(row["Close"]), "ema200": float(row["ema200"]), "conversion": float(row["conversion"]),
            "base": float(row["base"]), "close_26_ago": close_26}
    checks["values_present"] = bool(all(np.isfinite(v) for v in vals.values()))

    cond = {"conversion_gt_base": vals["conversion"] > vals["base"], "close_gt_ema200": vals["close"] > vals["ema200"],
            "close_gt_close_26_ago": vals["close"] > close_26,
            "conversion_lt_base": vals["conversion"] < vals["base"], "close_lt_ema200": vals["close"] < vals["ema200"]}
    entry, exit_ = bool(row["long_entry"]), bool(row["long_exit"])
    # guard: the script's flags must equal the conditions spelled out in the task prompt
    checks["flags_match_rules"] = (entry == (cond["conversion_gt_base"] and cond["close_gt_ema200"] and cond["close_gt_close_26_ago"])
                                   and exit_ == (cond["conversion_lt_base"] or cond["close_lt_ema200"]))
    checks["entry_and_exit_not_both"] = not (entry and exit_)

    # position the backtest model holds after this candle (orders from this candle fill at the next open)
    with contextlib.redirect_stdout(io.StringIO()):
        k = run_backtest(sig, BacktestConfig(start_date=str(df_closed.index[0].date())))
    open_trade = next((t for t in k.get("trades", []) if t.exit_date is None), None)  # no "trades" key before the first trade
    in_pos = open_trade is not None
    model_after = "LONG" if (in_pos and not exit_) or (not in_pos and entry) else "FLAT"
    checks["all_passed"] = all(checks.values())

    return {
        "strategy_version": strategy_version(),
        "data_source": SOURCE,
        "generated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_closed_date": str(last.date()),
        "bars": len(df_closed),
        **{k2: round(v, 2) for k2, v in vals.items()},
        "conditions": cond,
        "entry": entry,
        "exit": exit_,
        "distance_pct": {"close_vs_ema200": round((vals["close"] / vals["ema200"] - 1) * 100, 2),
                         "conversion_vs_base": round((vals["conversion"] / vals["base"] - 1) * 100, 2),
                         "close_vs_close_26_ago": round((vals["close"] / close_26 - 1) * 100, 2)},
        "model_position_after_close": model_after,
        "model_position_before_close": "LONG" if in_pos else "FLAT",
        "checks": checks,
    }


def main():
    ap = argparse.ArgumentParser(description="TK Cross > EMA200 Strat 4 — live BTC signal")
    ap.add_argument("--json", action="store_true", help="Print one JSON object (for the scheduled task)")
    ap.add_argument("--csv", help="Read candles from a TV/engine CSV instead of Binance (offline/testing)")
    ap.add_argument("--asof", help="Evaluate as if run at 00:30 UTC on the day after this date (testing)")
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    if args.asof:
        now = datetime.fromisoformat(args.asof).replace(tzinfo=timezone.utc) + timedelta(days=1, minutes=30)
    try:
        raw = load_csv(args.csv) if args.csv else fetch_binance()
        res = evaluate(closed_only(raw, now), now)
    except Exception as e:  # the task treats any non-JSON / error as "do not trade"
        res = {"error": f"{type(e).__name__}: {e}", "checks": {"all_passed": False}}
    if args.json:
        print(json.dumps(res, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o)))
    else:
        for k, v in res.items():
            print(f"{k:>28}: {v}")
    sys.exit(0 if res.get("checks", {}).get("all_passed") else 2)


if __name__ == "__main__":
    main()
