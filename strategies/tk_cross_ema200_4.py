"""
TK Cross > EMA200 Strat 4 — Ichimoku Tenkan/Kijun cross with EMA 200 trend filter.

Python port of tk_cross_ema200_4.pine (Pine v6, upgraded from the v3 original).

Logic (long-only):
- Entry: Conversion Line (9) > Base Line (26) AND Close > EMA(200)
  (level condition, re-checked every bar — not just on the cross bar)
  AND (v4) Close > Close[26]  (Chikou confirmation)
- Exit:  Conversion Line < Base Line  OR (v4) Close < EMA(200)  (risk-off exit)
- Order size: 100% of current equity (compounding, no leverage)
- Parabolic SAR / cloud / lagging span in the Pine are visual only.

Chart data: BINANCE:BTCUSDT 1D by default (data/BINANCE_BTCUSDT, 1D.csv —
            fetched from Binance's public API via ccxt)
Slippage: NOT simulated (set to 0) — requires tick-level data.

Deep backtest with a custom date range:
    python strategies/tk_cross_ema200_4.py --start 2020-01-01 --end 2024-12-31
    python strategies/tk_cross_ema200_4.py --data "BINANCE_ETHUSDT, 1D.csv"
Set the same Start Date / End Date in the TV strategy inputs to compare.
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from engine import (
    load_tv_export, read_tv_xlsx_dates,
    BacktestConfig, run_backtest, print_kpis, print_trades,
    calc_ema, calc_ichimoku,
)

# Trading-start floor: never trade earlier than this even if data exists.
INITIAL_CAPITAL = 1000.0


def tk_cross_ema200_v4_signals(df, conversion=9, base=26, span_b=52, displacement=26, ema_len=200,
                               use_chikou=True, chikou_len=26, use_risk_off=True):
    df = df.copy()
    ichi = calc_ichimoku(df["High"], df["Low"], conversion, base, span_b, displacement)
    df["conversion"] = ichi["conversion"]
    df["base"] = ichi["base"]
    df["ema200"] = calc_ema(df["Close"], ema_len)
    # NaN comparisons are False — matches Pine's na behaviour during warmup
    df["long_entry"] = (df["conversion"] > df["base"]) & (df["Close"] > df["ema200"])
    df["long_exit"] = df["conversion"] < df["base"]
    if use_chikou:
        df["long_entry"] &= df["Close"] > df["Close"].shift(chikou_len)
    if use_risk_off:
        df["long_exit"] |= df["Close"] < df["ema200"]
    return df


def main():
    parser = argparse.ArgumentParser(description="TK Cross > EMA200 Strat 4 backtest")
    parser.add_argument("--start", help="Trading start date YYYY-MM-DD (default: first bar with data)")
    parser.add_argument("--end", help="Trading end date YYYY-MM-DD (default: end of data)")
    parser.add_argument("--data", default="BINANCE_BTCUSDT, 1D.csv", help="CSV filename in data/")
    parser.add_argument("--trades", type=int, default=0, help="Max trades to list (0 = all)")
    parser.add_argument("--no-chikou", action="store_true", help="Disable the v4 Chikou entry confirmation")
    parser.add_argument("--no-risk-off", action="store_true", help="Disable the v4 close<EMA200 exit")
    args = parser.parse_args()

    df = load_tv_export(args.data)

    # Auto-detect: if XLSX exists (post-validation phase), cap backtest
    # window to what TV observed. Otherwise fall back to first-build mode.
    # Explicit --start / --end always win.
    xlsx_path = Path(__file__).resolve().parent / "tk_cross_ema200_4.xlsx"
    if xlsx_path.exists():
        dates = read_tv_xlsx_dates(xlsx_path)
        start_date, end_date = dates["pine_start"], dates["range_end"]
    else:
        start_date, end_date = str(df.index[0].date()), "2069-12-31"  # no date floor: windows are given per backtest
    start_date = args.start or start_date
    end_date = args.end or end_date

    df = tk_cross_ema200_v4_signals(df, use_chikou=not args.no_chikou, use_risk_off=not args.no_risk_off)

    config = BacktestConfig(
        initial_capital=INITIAL_CAPITAL,
        commission_pct=0.1,
        slippage_ticks=0,
        qty_type="percent_of_equity",
        qty_value=100.0,
        pyramiding=1,
        start_date=start_date,
        end_date=end_date,
    )
    kpis = run_backtest(df, config)

    warmup = df[df.index < pd.Timestamp(start_date)]
    first_ema = df["ema200"].first_valid_index()
    symbol = args.data.replace(".csv", "").replace("_", ":", 1)
    print("\n" + "=" * 60)
    print("  BACKTEST CONFIGURATION")
    print("=" * 60)
    print(f"  Chart Data:        {symbol} ({args.data}, Binance public API via ccxt)")
    print(f"  Data Range:        {df.index[0].date()} to {df.index[-1].date()} ({len(df)} bars)")
    print(f"  Requested Range:   {start_date} to {end_date}")
    print(f"  Warmup bars:       {len(warmup)} before start (EMA 200 first valid: {first_ema.date()})")
    print(f"  Initial Capital:   ${config.initial_capital:,.0f}")
    print(f"  Order Size:        {config.qty_value:.0f}% of equity (no leverage)")
    print(f"  Commission:        {config.commission_pct}%")
    print(f"  Slippage:          0 (NOT simulated — requires tick-level data)")
    print(f"  Margin Long/Short: 0% / 0%")
    print(f"  Pyramiding:        {config.pyramiding}")
    print(f"  Strategy:          Ichimoku 9/26/52/26, EMA 200 filter"
          f"{'' if args.no_chikou else ', Chikou 26 entry'}{'' if args.no_risk_off else ', close<EMA200 exit'}")
    print("=" * 60)
    if "error" in kpis:
        print(f"\n  {kpis['error']}")
        return
    print(f"  First Order:       {kpis['first_order_date']}")
    print(f"  Last Order:        {kpis['last_order_date']}")
    print_kpis(kpis)
    print_trades(kpis["trades"], max_trades=args.trades)


if __name__ == "__main__":
    main()
