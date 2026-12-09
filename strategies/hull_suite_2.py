"""
Hull Suite Strategy 2 — long while the Hull MA is rising, flat while falling.

Python port of hull_suite_2.pine (Pine v6, upgraded from the v4 original by
InSilico / DashTrader, long-only).

Logic (long-only):
- Entry: HULL > HULL[2]  (level condition, re-checked every bar)
- Exit:  HULL < HULL[2]
- Hull: HMA 55 on close by default (Ehma / Thma variants available)
- Order size: 100% of current equity (compounding, no leverage)

Chart data: BINANCE:BTCUSDT 1D by default (data/BINANCE_BTCUSDT, 1D.csv —
            fetched from Binance's public API via ccxt)
Slippage: NOT simulated (set to 0) — requires tick-level data.

Deep backtest with a custom date range:
    python strategies/hull_suite_2.py --start 2020-01-01 --end 2024-12-31
    python strategies/hull_suite_2.py --data "BINANCE_ETHUSDT, 1D.csv"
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
    get_source, calc_hma, calc_ehma, calc_thma,
)

# Trading-start floor: never trade earlier than this even if data exists.
TRADE_START_FLOOR = "2018-01-01"
INITIAL_CAPITAL = 1000.0


def hull_suite_signals(df, length=55, mode="Hma", source="close"):
    df = df.copy()
    src = get_source(df, source)
    if mode == "Hma":
        df["hull"] = calc_hma(src, length)
    elif mode == "Ehma":
        df["hull"] = calc_ehma(src, length)
    else:  # Thma — Pine calls THMA(src, length/2)
        df["hull"] = calc_thma(src, length // 2)
    hull_2 = df["hull"].shift(2)
    # NaN comparisons are False — matches Pine's na behaviour during warmup
    df["long_entry"] = df["hull"] > hull_2
    df["long_exit"] = df["hull"] < hull_2
    return df


def main():
    parser = argparse.ArgumentParser(description="Hull Suite Strategy 2 backtest")
    parser.add_argument("--start", help=f"Trading start date YYYY-MM-DD (min {TRADE_START_FLOOR})")
    parser.add_argument("--end", help="Trading end date YYYY-MM-DD (default: end of data)")
    parser.add_argument("--data", default="BINANCE_BTCUSDT, 1D.csv", help="CSV filename in data/")
    parser.add_argument("--length", type=int, default=55, help="Hull length")
    parser.add_argument("--mode", default="Hma", choices=["Hma", "Ehma", "Thma"], help="Hull variation")
    parser.add_argument("--trades", type=int, default=0, help="Max trades to list (0 = all)")
    args = parser.parse_args()

    df = load_tv_export(args.data)

    # Auto-detect: if XLSX exists (post-validation phase), cap backtest
    # window to what TV observed. Otherwise fall back to first-build mode.
    # Explicit --start / --end always win.
    xlsx_path = Path(__file__).resolve().parent / "hull_suite_2.xlsx"
    if xlsx_path.exists():
        dates = read_tv_xlsx_dates(xlsx_path)
        start_date, end_date = dates["pine_start"], dates["range_end"]
    else:
        start_date, end_date = TRADE_START_FLOOR, "2069-12-31"
    start_date = args.start or start_date
    end_date = args.end or end_date
    if start_date < TRADE_START_FLOOR:  # ISO strings sort chronologically
        print(f"  ⚠  --start {start_date} is before the {TRADE_START_FLOOR} floor → raised to {TRADE_START_FLOOR}")
        start_date = TRADE_START_FLOOR

    df = hull_suite_signals(df, length=args.length, mode=args.mode)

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
    first_hull = df["hull"].first_valid_index()
    symbol = args.data.replace(".csv", "").replace("_", ":", 1)
    print("\n" + "=" * 60)
    print("  BACKTEST CONFIGURATION")
    print("=" * 60)
    print(f"  Chart Data:        {symbol} ({args.data}, exchange public API via ccxt)")
    print(f"  Data Range:        {df.index[0].date()} to {df.index[-1].date()} ({len(df)} bars)")
    print(f"  Requested Range:   {start_date} to {end_date}")
    print(f"  Warmup bars:       {len(warmup)} before start (Hull first valid: {first_hull.date()})")
    print(f"  Initial Capital:   ${config.initial_capital:,.0f}")
    print(f"  Order Size:        {config.qty_value:.0f}% of equity (no leverage)")
    print(f"  Commission:        {config.commission_pct}%")
    print(f"  Slippage:          0 (NOT simulated — requires tick-level data)")
    print(f"  Margin Long/Short: 0% / 0%")
    print(f"  Pyramiding:        {config.pyramiding}")
    print(f"  Strategy:          Hull Suite ({args.mode} {args.length}, source close), long-only")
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
