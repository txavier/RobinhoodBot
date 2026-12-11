#!/usr/bin/env python3
"""Offline, fixed-candidate exit comparison on chronological windows."""

import argparse
from bisect import bisect_left
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_intraday import (
    IntradayBacktester, IntradayTradingStrategy, SellReason, TradeType,
    chronological_windows, compute_market_conditions,
)

MARKET_SYMBOLS = ('SPY', 'DIA', 'QQQ')
# First block: supplied live values. Second block: nonsecret sample settings, not verified live.
STRATEGY_DEFAULTS = {
    **{k: v for k, v in vars(IntradayTradingStrategy()).items() if not k.startswith('vol_')},
    'take_profit_pct': .58, 'use_stop_loss': False, 'stop_loss_pct': 7,
    'use_trailing_stop': True, 'trailing_stop_pct': 3.7, 'trailing_stop_floor_pct': .3,
    'use_profit_before_eod': True,
    'short_sma': 5, 'long_sma': 60, 'golden_cross_buy_days': 8,
    'short_sma_downtrend': 6, 'short_sma_take_profit': 9, 'long_sma_take_profit': 12,
    'use_dynamic_sma': True, 'use_market_filter': True, 'uptrend_threshold_pct': .4,
    'major_downtrend_threshold_pct': 2.3, 'use_momentum_check': False,
    'use_slope_ordering': False, 'slope_threshold': .0015, 'use_eod_filter': False,
    'use_price_5hr_check': False, 'use_price_cross_check': True,
    'use_price_cap': True, 'price_cap_value': 4977,
}
PORTFOLIO_DEFAULTS = {'initial_capital': 10000.0, 'max_positions': 5,
                      'max_position_pct': 5.0, 'use_total_investment_cap': 2,
                      'day_trade_limit': 3}


def load_baseline(path):
    """Read only a sanitized JSON override; never load the bot's config module."""
    settings = json.loads(Path(path).read_text()) if path else {}
    if not isinstance(settings, dict) or settings.keys() - {'strategy', 'portfolio'}:
        raise ValueError('Baseline JSON must contain only strategy and/or portfolio objects')
    merged = []
    for section, defaults in [('strategy', STRATEGY_DEFAULTS), ('portfolio', PORTFOLIO_DEFAULTS)]:
        values = settings.get(section, {})
        if not isinstance(values, dict) or values.keys() - defaults.keys():
            raise ValueError(f'Unknown or malformed fields in baseline {section}')
        for key, value in values.items():
            default = defaults[key]
            if isinstance(default, bool):
                valid = type(value) is bool
            elif 'sma' in key or key in ('golden_cross_buy_days', 'max_positions',
                                        'use_total_investment_cap', 'day_trade_limit'):
                valid = type(value) is int and value >= 0
            else:
                valid = type(value) in (int, float) and math.isfinite(value)
            if not valid:
                raise ValueError(f'Invalid value for baseline {section}.{key}')
        merged.append({**defaults, **values})
    strategy, portfolio = merged
    periods = ('short_sma', 'long_sma', 'short_sma_downtrend', 'short_sma_take_profit',
               'long_sma_take_profit')
    if (any(strategy[k] < 1 for k in periods) or strategy['short_sma'] >= strategy['long_sma']
            or portfolio['initial_capital'] <= 0 or not 0 < portfolio['max_position_pct'] <= 100
            or portfolio['max_positions'] < 1 or portfolio['use_total_investment_cap'] not in (0, 1, 2)):
        raise ValueError('Invalid SMA periods or portfolio sizing settings')
    return strategy, portfolio


def load_bars(path):
    bars = pd.read_csv(path, usecols=['symbol', 'datetime', 'open', 'close'],
                       dtype={'symbol': 'string', 'datetime': 'string'})
    if bars.empty or bars['symbol'].isna().any() or not bars['symbol'].str.strip().ne('').all():
        raise ValueError('CSV must contain bars with nonempty symbols')
    if not bars['datetime'].str.contains(r'(?:Z|[+-]\d{2}:?\d{2})$', na=False).all():
        raise ValueError('CSV datetime values must include an explicit UTC offset or Z')
    timestamps = bars['datetime'].map(lambda value: datetime.fromisoformat(value.replace('Z', '+00:00')))
    bars['datetime'] = pd.to_datetime(timestamps, utc=True).dt.tz_convert('America/New_York')
    bars['date'] = bars['datetime'].dt.date
    bars['symbol'] = bars['symbol'].str.strip().str.upper()
    prices = bars[['open', 'close']].apply(pd.to_numeric)
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError('CSV prices must be finite and positive')
    bars[['open', 'close']] = prices
    if bars.duplicated(['symbol', 'datetime']).any():
        raise ValueError('CSV contains duplicate symbol/timestamp bars')
    minutes = bars['datetime'].dt.hour * 60 + bars['datetime'].dt.minute
    if (bars['datetime'].dt.day_of_week >= 5).any() or not minutes.between(570, 960).all():
        raise ValueError('CSV must contain only regular-session Eastern timestamps')
    bars = bars.sort_values('datetime')
    return {sym: frame.reset_index(drop=True) for sym, frame in bars.groupby('symbol', sort=True)}


def lagged_market_cache(raw, test_dates, strategy):
    # Daily close is a future input for the same day's intraday signals. Publish
    # it only to later sessions. Compute through the fold boundary, not beyond it.
    conditions = compute_market_conditions(
        {sym: {d: row for d, row in days.items() if d < test_dates[-1]}
         for sym, days in raw.items()},
        strategy.uptrend_threshold_pct, strategy.major_downtrend_threshold_pct,
        strategy.use_momentum_check,
    )
    dates = conditions['date'].tolist()
    rows = []
    for day in test_dates:
        j = bisect_left(dates, day) - 1
        if j < 0:
            raise ValueError(f'No prior completed market session for {day}')
        rows.append({**conditions.iloc[j].to_dict(), 'date': day})
    return pd.DataFrame(rows)


def compare(args):
    strategy, portfolio = load_baseline(args.baseline_json)
    data = load_bars(args.data_file)
    symbols = args.symbols.split(',') if args.symbols else sorted(data.keys() - set(MARKET_SYMBOLS))
    symbols = [s.strip().upper() for s in symbols]
    if not symbols or len(set(symbols)) != len(symbols) or set(symbols) - data.keys():
        raise ValueError('Requested trade symbols must be unique and present in the CSV')
    dates = sorted(set().union(*(set(data[sym]['date']) for sym in symbols)))
    if not 0 < args.holdout_days < len(dates):
        raise ValueError('Holdout must contain at least one session and leave development history')
    development, holdout = dates[:-args.holdout_days], dates[-args.holdout_days:]
    windows = list(chronological_windows(development, args.walkforward_windows))
    if not 0 < args.net_profit_floor_pct < math.inf or args.vol_lookback < 2:
        raise ValueError('Profit floor must be positive and volatility needs at least two prior returns')
    vol = {'vol_lookback': args.vol_lookback, 'vol_multiplier': args.vol_multiplier,
           'vol_min_pct': args.vol_min_pct, 'vol_max_pct': args.vol_max_pct}
    candidates = {
        'baseline': ({}, {}),
        'net_floor': ({}, {'net_profit_floor_pct': args.net_profit_floor_pct}),
        'net_floor_eod_off': ({'use_profit_before_eod': False},
                              {'net_profit_floor_pct': args.net_profit_floor_pct}),
        'volatility_stop': (vol, {}),
    }
    costs = {'fee_bps': args.fee_bps, 'slippage_bps': args.slippage_bps}
    market = {}
    if strategy['use_market_filter'] or strategy['use_dynamic_sma']:
        for sym in MARKET_SYMBOLS:
            if sym not in data or set(dates) - set(data[sym]['date']):
                raise ValueError(f'{sym} must cover every equity session for market-dependent settings')
            market[sym] = data[sym].groupby('date').agg({'open': 'first', 'close': 'last'}).to_dict('index')

    def evaluate(history, test):
        scoped = {sym: data[sym].loc[data[sym]['date'] <= test[-1]].reset_index(drop=True)
                  for sym in symbols}
        market_cache = lagged_market_cache(market, test, IntradayTradingStrategy(**strategy)) if market else pd.DataFrame()
        scores = {}
        for name, (strategy_delta, engine_delta) in candidates.items():
            engine = IntradayBacktester(**portfolio, **costs, **engine_delta,
                                        strategy=IntradayTradingStrategy(**{**strategy, **strategy_delta}))
            metrics = engine.run(symbols, use_real_data=True, verbose=False,
                                 real_data_cache=scoped, real_market_cache=market_cache,
                                 trade_from=test[0])
            forced = sum(t.reason == SellReason.END_OF_BACKTEST.value for t in engine.trades)
            profit_signals = {SellReason.TAKE_PROFIT.value, SellReason.TRAILING_STOP.value,
                              SellReason.PROFIT_BEFORE_EOD.value}
            profit_exits = [reason for reason in metrics['exit_reasons']
                            if profit_signals.intersection(reason.split(','))]
            profit_count = sum(metrics['exit_reasons'][r]['count'] for r in profit_exits)
            profit_pnl = sum(metrics['exit_reasons'][r]['total_pnl'] for r in profit_exits)
            scores[name] = {
                'net_pnl': metrics['total_return'], 'net_return_pct': metrics['total_return_pct'],
                'max_drawdown': metrics['max_drawdown'], 'max_drawdown_pct': metrics['max_drawdown_pct'],
                'round_trips': metrics['sell_trades'], 'forced_exits': forced,
                'profit_signal_exits': profit_count,
                'profit_signal_mean_net_pnl': round(profit_pnl / profit_count, 2) if profit_count else None,
                'execution_cost': round(math.fsum(t.execution_cost for t in engine.trades), 2),
                'gross_turnover': round(math.fsum(t.total_value for t in engine.trades), 2),
                'exit_counts': {r: info['count'] for r, info in metrics['exit_reasons'].items()},
            }
        for score in scores.values():
            score['net_pnl_delta_vs_baseline'] = round(score['net_pnl'] - scores['baseline']['net_pnl'], 2)
            score['drawdown_pct_point_delta_vs_baseline'] = round(
                score['max_drawdown_pct'] - scores['baseline']['max_drawdown_pct'], 2)
        return {'history_start': str(history[0]), 'history_end': str(history[-1]),
                'history_sessions': len(history), 'start': str(test[0]), 'end': str(test[-1]),
                'sessions': len(test), 'candidates': scores}

    folds = [evaluate(history, test) for history, test in windows]
    totals = {}
    for name in candidates:
        rows = [fold['candidates'][name] for fold in folds]
        totals[name] = {
            'sum_net_pnl': round(math.fsum(row['net_pnl'] for row in rows), 2),
            'worst_fold_drawdown': max(row['max_drawdown'] for row in rows),
            'worst_fold_drawdown_pct': max(row['max_drawdown_pct'] for row in rows),
            'round_trips': sum(row['round_trips'] for row in rows),
            'forced_exits': sum(row['forced_exits'] for row in rows),
            'execution_cost': round(math.fsum(row['execution_cost'] for row in rows), 2),
        }
    return {'data_file': str(args.data_file), 'symbols': symbols, 'per_side_costs': costs,
            'baseline': {'strategy': strategy, 'portfolio': portfolio},
            'candidate_deltas': {name: {'strategy': s, 'engine': e} for name, (s, e) in candidates.items()},
            'walkforward': {'windows': folds, 'summary': totals},
            'holdout': evaluate(development, holdout)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-file', required=True, type=Path, help='Local historical bar CSV')
    parser.add_argument('--baseline-json', type=Path, help='Sanitized strategy/portfolio overrides')
    parser.add_argument('--symbols', help='Ordered comma-separated trade universe; defaults to non-index symbols')
    parser.add_argument('--fee-bps', required=True, type=float, help='Per-side fee in basis points')
    parser.add_argument('--slippage-bps', required=True, type=float, help='Per-side spread/slippage in basis points')
    parser.add_argument('--holdout-days', type=int, default=10)
    parser.add_argument('--walkforward-windows', type=int, default=3)
    parser.add_argument('--net-profit-floor-pct', type=float, default=0.75)
    parser.add_argument('--vol-lookback', type=int, default=14)
    parser.add_argument('--vol-multiplier', type=float, default=2.0)
    parser.add_argument('--vol-min-pct', type=float, default=0.75)
    parser.add_argument('--vol-max-pct', type=float, default=3.0)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(compare(args), indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
