"""
Live daily signal for Hull Suite Strategy 4 (Hull 55 + BTC BMSB regime) on a BINANCE:<COIN>USDT 1D chart.

Used by the HullSuite-<COIN> scheduled tasks. Downloads the full daily history of
the traded coin AND of BTC/USDT (the regime symbol) from Binance's public API
(ccxt), drops the still-open candles, validates both series, and evaluates the
strategy on the latest CLOSED candle with exactly the same signal function the
backtests use (hull_suite_bmsb_regime_signals). The BTC Bull Market Support Band (20W SMA + 21W EMA)
is built from the closed BTC daily candles on Mon–Sun weeks; a week only counts once its Sunday
candle has closed (TradingView request.security(..., "W", ..., lookahead_off)).

Output (--json): one JSON object with the indicator values, entry/exit flags,
the position the backtest model holds after that candle, and data checks.
The task trades on entry/exit only if checks.all_passed is true.

    python strategies/live/hull_v4_signal.py --symbol DOGE/USDT --json
    python strategies/live/hull_v4_signal.py --symbol DOGE/USDT --json --csv "data/BINANCE_DOGEUSDT, 1D.csv" --regime-csv "data/BINANCE_BTCUSDT, 1D.csv"
    python strategies/live/hull_v4_signal.py --symbol DOGE/USDT --json --asof 2024-08-05   # replay a past day (with the CSVs)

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
from hull_suite_4 import hull_suite_bmsb_regime_signals, weekly_bmsb

REGIME_SYMBOL = "BTC/USDT"
PINE_FILE = ROOT / "strategies" / "hull_suite_4.pine"
HISTORY_START = "2017-08-17"   # fetch everything Binance has — keeps the BTC weekly band identical to the backtest
MIN_BARS = 300                 # traded coin: Hull 55 warmup (~62 bars) with wide margin
MIN_REGIME_BARS = 400          # BTC: 21 weekly bars for the BMSB, with wide margin
GAP_CHECK_BARS = 300           # the most recent bars of both series must be consecutive days
DEFAULT_PROXY = "http://127.0.0.1:7897"


def strategy_version():
    m = re.search(r'strategy\("([^"]+)"', PINE_FILE.read_text())
    return m.group(1) if m else None


def fetch_binance(symbol, retries=4):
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
                chunk = ex.fetch_ohlcv(symbol, "1d", since=since, limit=1000)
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


def _series_checks(df, min_bars, yesterday, prefix):
    recent = df.index[-GAP_CHECK_BARS:]
    o, h, l, c = (df[k].iloc[-1] for k in ["Open", "High", "Low", "Close"])
    return {
        f"{prefix}enough_history": len(df) >= min_bars,
        f"{prefix}no_missing_days": bool((pd.Series(recent).diff().dropna() == pd.Timedelta(days=1)).all()),
        f"{prefix}fresh_last_closed_is_yesterday_utc": df.index[-1].date() == yesterday,
        f"{prefix}ohlc_sane": bool(min(o, h, l, c) > 0 and h >= max(o, c) and l <= min(o, c)),
    }


def evaluate(coin, btc, now_utc, symbol):
    """Strategy flags on the latest closed candle + data checks + model position."""
    yesterday = (now_utc - timedelta(days=1)).date()
    checks = {**_series_checks(coin, MIN_BARS, yesterday, ""),
              **_series_checks(btc, MIN_REGIME_BARS, yesterday, "btc_")}
    checks["same_last_date_as_btc"] = coin.index[-1] == btc.index[-1]

    sig = hull_suite_bmsb_regime_signals(coin, btc)
    row = sig.iloc[-1]
    hull_2 = float(sig["hull"].iloc[-3]) if len(sig) >= 3 else float("nan")
    sma, ema = float(row["regime_bmsb_sma"]), float(row["regime_bmsb_ema"])
    vals = {"close": float(row["Close"]), "hull": float(row["hull"]), "hull_2_bars_ago": hull_2,
            "btc_close": float(btc["Close"].iloc[-1]), "btc_bmsb_sma20w": sma, "btc_bmsb_ema21w": ema}
    checks["values_present"] = bool(all(np.isfinite(v) for v in vals.values()))

    # the band in use must come from the latest week whose Sunday candle has closed: recomputing it
    # from BTC candles cut at that Sunday must give the same value (no partial week leaks in)
    sundays = btc.index[btc.index.day_of_week == 6]
    week_end = sundays[-1] if len(sundays) else None
    checks["bmsb_from_closed_weeks_only"] = bool(
        week_end is not None and np.isclose(weekly_bmsb(btc.loc[:week_end])["sma"].iloc[-1], sma)
        and np.isclose(weekly_bmsb(btc.loc[:week_end])["ema"].iloc[-1], ema))
    upper = max(sma, ema)

    cond = {"hull_rising": vals["hull"] > hull_2, "hull_falling": vals["hull"] < hull_2,
            "btc_risk_on": vals["btc_close"] > upper}
    entry, exit_ = bool(row["long_entry"]), bool(row["long_exit"])
    # guard: the script's flags must equal the conditions spelled out in the task prompt
    checks["flags_match_rules"] = (entry == (cond["hull_rising"] and cond["btc_risk_on"])
                                   and exit_ == (cond["hull_falling"] or not cond["btc_risk_on"]))
    checks["entry_and_exit_not_both"] = not (entry and exit_)

    # position the backtest model holds after this candle (orders from this candle fill at the next open)
    with contextlib.redirect_stdout(io.StringIO()):
        k = run_backtest(sig, BacktestConfig(start_date=str(coin.index[0].date())))
    open_trade = next((t for t in k.get("trades", []) if t.exit_date is None), None)  # no "trades" key before the first trade
    in_pos = open_trade is not None
    model_after = "LONG" if (in_pos and not exit_) or (not in_pos and entry) else "FLAT"
    checks["all_passed"] = all(checks.values())

    base = symbol.split("/")[0]
    return {
        "strategy_version": strategy_version(),
        "symbol": symbol,
        "data_source": f"BINANCE:{base}USDT 1D + regime BINANCE:BTCUSDT 1D, weekly BMSB from closed Mon-Sun weeks "
                       f"(Binance public API via ccxt)",
        "generated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_closed_date": str(coin.index[-1].date()),
        "btc_bmsb_week_ending": str(week_end.date()) if week_end is not None else None,
        "bars": len(coin),
        "btc_bars": len(btc),
        **{k2: (round(v, 6) if k2 in ("close", "hull", "hull_2_bars_ago") else round(v, 2)) for k2, v in vals.items()},
        "btc_bmsb_upper": round(upper, 2),
        "conditions": cond,
        "entry": entry,
        "exit": exit_,
        "distance_pct": {"hull_vs_hull_2_bars_ago": round((vals["hull"] / hull_2 - 1) * 100, 3),
                         "btc_close_vs_bmsb_upper": round((vals["btc_close"] / upper - 1) * 100, 2)},
        "model_position_after_close": model_after,
        "model_position_before_close": "LONG" if in_pos else "FLAT",
        "checks": checks,
    }


def main():
    ap = argparse.ArgumentParser(description="Hull Suite Strategy 4 — live signal (Hull 55 + BTC BMSB regime)")
    ap.add_argument("--symbol", required=True, help="Binance spot pair of the traded coin, e.g. DOGE/USDT")
    ap.add_argument("--json", action="store_true", help="Print one JSON object (for the scheduled task)")
    ap.add_argument("--csv", help="Read the coin's candles from a CSV instead of Binance (offline/testing)")
    ap.add_argument("--regime-csv", help="Read BTC candles from a CSV instead of Binance (offline/testing)")
    ap.add_argument("--asof", help="Evaluate as if run at 00:30 UTC on the day after this date (testing)")
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    if args.asof:
        now = datetime.fromisoformat(args.asof).replace(tzinfo=timezone.utc) + timedelta(days=1, minutes=30)
    try:
        coin = load_csv(args.csv) if args.csv else fetch_binance(args.symbol)
        btc = load_csv(args.regime_csv) if args.regime_csv else fetch_binance(REGIME_SYMBOL)
        res = evaluate(closed_only(coin, now), closed_only(btc, now), now, args.symbol)
    except Exception as e:  # the task treats any error as "do not trade"
        res = {"error": f"{type(e).__name__}: {e}", "checks": {"all_passed": False}}
    if args.json:
        print(json.dumps(res, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o)))
    else:
        for k, v in res.items():
            print(f"{k:>28}: {v}")
    sys.exit(0 if res.get("checks", {}).get("all_passed") else 2)


if __name__ == "__main__":
    main()
