"""
Hull Suite Strategy 4 — Hull Suite 3 with the BTC regime read from BTC's Bull Market
Support Band (20W SMA + 21W EMA) instead of BTC's daily 200 EMA.

Python port of hull_suite_4.pine (Pine v6).

Logic (long-only):
- Entry: HULL > HULL[2]  AND  BTC close > BTC BMSB (above BOTH the 20W SMA and the 21W EMA)
- Exit:  HULL < HULL[2]  OR   BTC close <= upper BMSB line   (risk-off exit)
- Hull: HMA 55 on close by default; regime symbol BINANCE:BTCUSDT
- BMSB: weekly bars (Mon–Sun, Binance) of BTC; a week's value is visible from the daily
  bar that closes that week (Sunday) — request.security(..., "W", ..., lookahead_off)
- Order size: 100% of current equity (compounding, no leverage)

Why: in-sample analysis of Hull Suite 3 on DOGE 1D (2019-07 → 2022-12) found that
the BTC EMA200 regime flips often (96 flips since 2018 vs 70 for the BMSB) and lets
whipsaw entries/exits through; the weekly band is smoother and turned risk-off a few
days earlier in the May-2021 top. Of the three indicators tested (Supertrend, BMSB,
Breakout swing-low), only the BMSB regime improved the in-sample result without
depending on the 2021 meme spike (ex-2021 log return 0.26 vs 0.13). One-shot OOS
(DOGE 2023 → now) and an independent test on SOL both passed; improved profit on
41 of 65 other coins (median 1.14x), drawdown lower on 47; all 6 BMSB length/mode
variants beat v3 (no parameter spike).

Chart data: BINANCE:DOGEUSDT 1D by default (+ BINANCE:BTCUSDT 1D for the regime),
            fetched from Binance's public API via ccxt.
Slippage: NOT simulated (set to 0) — requires tick-level data.

    python strategies/hull_suite_4.py
    python strategies/hull_suite_4.py --data "BINANCE_SOLUSDT, 1D.csv"
    python strategies/hull_suite_4.py --start 2023-01-01
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from engine import (
    load_tv_export, read_tv_xlsx_dates,
    BacktestConfig, run_backtest, print_kpis, print_trades,
    calc_sma, calc_ema,
)
from hull_suite_2 import hull_suite_signals

INITIAL_CAPITAL = 1000.0
REGIME_DATA = "BINANCE_BTCUSDT, 1D.csv"


def weekly_bmsb(daily, sma_len=20, ema_len=21):
    """BMSB of a daily series on weekly bars (weeks Mon–Sun, labelled by their Sunday).
    lookahead_off reveal: daily bar d sees the latest week whose Sunday <= d."""
    wk = daily["Close"].resample("W-SUN").last()
    band = pd.DataFrame({"sma": calc_sma(wk, sma_len), "ema": calc_ema(wk, ema_len)})
    return band.reindex(daily.index, method="ffill")


def hull_suite_bmsb_regime_signals(df, regime_df, length=55, mode="Hma", bmsb_sma=20, bmsb_ema=21,
                                   use_regime=True, risk_off_exit=True):
    df = hull_suite_signals(df, length=length, mode=mode)
    if not use_regime:
        return df
    band = weekly_bmsb(regime_df, bmsb_sma, bmsb_ema)
    upper = band.max(axis=1, skipna=False)          # na until both lines exist -> risk-off (no entries)
    risk_on = (regime_df["Close"] > upper).reindex(df.index).fillna(False).astype(bool)
    df["regime_close"] = regime_df["Close"].reindex(df.index)
    df["regime_bmsb_sma"] = band["sma"].reindex(df.index)
    df["regime_bmsb_ema"] = band["ema"].reindex(df.index)
    df["risk_on"] = risk_on
    df["long_entry"] = df["long_entry"] & risk_on
    if risk_off_exit:
        df["long_exit"] = df["long_exit"] | ~risk_on
    return df


def main():
    parser = argparse.ArgumentParser(description="Hull Suite Strategy 4 backtest")
    parser.add_argument("--start", help="Trading start date YYYY-MM-DD (default: first bar with data)")
    parser.add_argument("--end", help="Trading end date YYYY-MM-DD (default: end of data)")
    parser.add_argument("--data", default="BINANCE_DOGEUSDT, 1D.csv", help="CSV filename in data/")
    parser.add_argument("--length", type=int, default=55, help="Hull length")
    parser.add_argument("--mode", default="Hma", choices=["Hma", "Ehma", "Thma"], help="Hull variation")
    parser.add_argument("--bmsb-sma", type=int, default=20, help="BMSB weekly SMA length")
    parser.add_argument("--bmsb-ema", type=int, default=21, help="BMSB weekly EMA length")
    parser.add_argument("--no-regime", action="store_true", help="Disable the BTC regime filter (= Hull Suite 2)")
    parser.add_argument("--no-risk-off-exit", action="store_true", help="Keep the entry filter but drop the risk-off exit")
    parser.add_argument("--trades", type=int, default=0, help="Max trades to list (0 = all)")
    args = parser.parse_args()

    df = load_tv_export(args.data)
    btc = load_tv_export(REGIME_DATA)

    xlsx_path = Path(__file__).resolve().parent / "hull_suite_4.xlsx"
    if xlsx_path.exists():
        dates = read_tv_xlsx_dates(xlsx_path)
        start_date, end_date = dates["pine_start"], dates["range_end"]
    else:
        start_date, end_date = str(df.index[0].date()), "2069-12-31"  # no date floor: windows are given per backtest
    start_date = args.start or start_date
    end_date = args.end or end_date

    df = hull_suite_bmsb_regime_signals(df, btc, length=args.length, mode=args.mode, bmsb_sma=args.bmsb_sma,
                                        bmsb_ema=args.bmsb_ema, use_regime=not args.no_regime,
                                        risk_off_exit=not args.no_risk_off_exit)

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

    symbol = args.data.replace(".csv", "").replace("_", ":", 1)
    regime = "off" if args.no_regime else (
        f"BINANCE:BTCUSDT close > BMSB ({args.bmsb_sma}W SMA & {args.bmsb_ema}W EMA) for entries"
        + ("" if args.no_risk_off_exit else "; exit when not above"))
    print("\n" + "=" * 60)
    print("  BACKTEST CONFIGURATION")
    print("=" * 60)
    print(f"  Chart Data:        {symbol} ({args.data}, exchange public API via ccxt)")
    print(f"  Regime Data:       BINANCE:BTCUSDT 1D ({REGIME_DATA}), weekly bars built Mon–Sun")
    print(f"  Data Range:        {df.index[0].date()} to {df.index[-1].date()} ({len(df)} bars)")
    print(f"  Requested Range:   {start_date} to {end_date}")
    print(f"  Initial Capital:   ${config.initial_capital:,.0f}")
    print(f"  Order Size:        {config.qty_value:.0f}% of equity (no leverage)")
    print(f"  Commission:        {config.commission_pct}%")
    print(f"  Slippage:          0 (NOT simulated — requires tick-level data)")
    print(f"  Margin Long/Short: 0% / 0%")
    print(f"  Strategy:          Hull Suite ({args.mode} {args.length}), long-only")
    print(f"  Regime Filter:     {regime}")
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
