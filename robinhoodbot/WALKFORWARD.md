# Offline intraday exit comparison

Run from the repository root in a Python environment with `numpy`, `pandas`, `scipy`, and `ta` installed. The comparison reads two local inputs at most: a historical CSV and an optional **sanitized** baseline JSON. It does not load bot config, download data, or call Robinhood. A missing/unusable input is an error, not a synthetic-data fallback.

```sh
python robinhoodbot/walkforward_intraday.py \
  --data-file /path/to/real-hourly-bars.csv \
  --baseline-json /path/to/sanitized-baseline.json \
  --holdout-days 20 --walkforward-windows 3 \
  --fee-bps 1 --slippage-bps 5 > walkforward-report.json
python -m pytest -q robinhoodbot/test_walkforward_intraday.py
```

The example costs are **per side** and illustrative, not Robinhood rates. Choose realistic costs before viewing the holdout; consider predeclared low/base/high scenarios. Omit `--baseline-json` to use the supplied live exit values and 5% sizing, with remaining strategy inputs taken from allowlisted `config.py.sample` settings where available and engine defaults otherwise. The report includes the effective baseline and candidate deltas. Use a sanitized JSON object with `strategy` and/or `portfolio` overrides, for example `{"strategy":{"short_sma":5,"long_sma":60},"portfolio":{"initial_capital":10000,"max_positions":5}}`. Use the report or `STRATEGY_DEFAULTS` and `PORTFOLIO_DEFAULTS` for exact accepted keys. Do not pass the live config or any credentials. Sample settings, available-history growth filter, and portfolio settings are not verified live defaults.

## Data contract

CSV headers: `symbol,datetime,open,close` (extra columns ignored). Use historical regular-session **hourly** OHLC, including `SPY`, `DIA`, and `QQQ` on all equity sessions if either market filter or dynamic SMA is enabled. Index symbols are not traded by default; `--symbols AAPL,MSFT` sets the trade universe and its tie-break order. Use offset-qualified timestamps (e.g. `2025-06-02T10:30:00-04:00`), labeled at **bar completion**, not bar open. Prices must be positive and finite; duplicate symbol/timestamp rows are rejected. Session dates and the EOD rules use New York time. Provide consistent adjustments and a point-in-time universe; the command cannot verify source authenticity, exact bar cadence/session completeness, corporate actions, or survivorship bias.

## What is scored

| Candidate | Difference from baseline |
|---|---|
| `baseline` | Existing exits; supplied gross take profit 0.58%, fixed loss off, trailing 3.7% with 0.3% gross floor, EOD profit exit on |
| `net_floor` | Take-profit, positive trailing, and profit-before-EOD signals additionally require at least 0.75% net return on entry cost after both sides' costs |
| `net_floor_eod_off` | Same net floor; only the profit-before-EOD sell trigger is disabled, not the late-buy filter |
| `volatility_stop` | Baseline plus a loss exit at 2× standard deviation of 14 prior close-to-close returns, bounded to 0.75–3.0% below entry; inactive until enough returns exist |

Death-cross, sudden-drop, fixed stop if configured, and forced exits are never blocked by the floor. The stop estimate excludes the current return, but close-to-close returns can include overnight gaps. Parameters can be overridden via `--help`; fix them before looking at holdout results.

The last `--holdout-days` observed equity sessions are scored separately. Earlier dates are split into an initial history block then non-overlapping walk-forward scoring blocks. Each simulation starts flat with identical capital. Prior bars warm the indicators only; no candidate is fitted, retuned, or selected in the runner. Window-end positions are liquidated with costs; when a name lacks a final bar it uses its latest available mark. Walk-forward summary sums separate-window net P&L and reports the worst single-window drawdown (not a compounded equity curve). The final holdout is not included in that summary.

Compare **holdout net P&L** and **maximum drawdown** together, then inspect fold consistency, exit counts, turnover, and average net P&L of profit-signal exits. Fewer trades alone do not establish a benefit. Separate market data is derived from the prior completed day to avoid using the current session's final index closes for earlier equity decisions. This deliberately approximates the live market filter. Equity is net liquidation value, with last available marks for missing bars. Hourly close-price fills plus uniform basis-point costs do not model latency, liquidity, gaps within a bar, broker rules, or taxes. Repeated holdout tuning invalidates its out-of-sample interpretation.
