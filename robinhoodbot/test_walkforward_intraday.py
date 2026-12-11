from datetime import date

import pandas as pd
import pytest

from backtest_intraday import IntradayBacktester, IntradayTradingStrategy


def test_round_trip_charges_cash_and_drawdown_on_both_sides():
    bt = IntradayBacktester(initial_capital=1000, max_position_pct=50,
                            use_total_investment_cap=2, fee_bps=25, slippage_bps=75)
    ts = pd.Timestamp('2024-01-03 10:30')
    assert bt.calculate_position_size(100) == 4  # five would exceed the all-in cap
    assert bt.execute_buy('A', 100, 4, ts, 'entry')
    assert bt.cash == pytest.approx(596)
    bt.equity_curve.append((ts, bt.get_portfolio_value({'A': 100})))
    assert bt.equity_curve[-1][1] == pytest.approx(992)  # net liquidation value
    assert bt.execute_sell('A', 100, ts, 'exit')
    assert bt.cash == pytest.approx(992)
    stats = bt._calculate_results(['A'], ts, ts)
    assert stats['total_return'] == pytest.approx(-8)
    assert stats['max_drawdown'] == pytest.approx(8)
    assert stats['exit_reasons']['exit']['total_pnl'] == pytest.approx(-8)
    assert sum(trade.execution_cost for trade in bt.trades) == pytest.approx(8)


def test_prior_bars_warm_indicators_but_never_trade():
    ts = pd.date_range('2024-01-03 10:00', periods=8, freq='h').append(
        pd.date_range('2024-01-04 10:00', periods=2, freq='h'))
    bars = pd.DataFrame({'datetime': ts, 'date': ts.date,
                         'close': [110, 109, 108, 107, 106, 105, 110, 111, 112, 113]})
    bt = IntradayBacktester(strategy=IntradayTradingStrategy(
        short_sma=2, long_sma=4, use_dynamic_sma=False, use_slope_ordering=False,
        use_market_filter=False, use_eod_filter=False, use_profit_before_eod=False,
        use_five_year_check=False, use_price_5hr_check=False, take_profit_pct=99),
        use_total_investment_cap=2, fee_bps=10)
    bt.run(['A'], use_real_data=True, real_data_cache={'A': bars},
           real_market_cache=pd.DataFrame(), verbose=False, trade_from=date(2024, 1, 4))
    assert [t.timestamp for t in bt.trades] == list(ts[-2:])
    assert all(timestamp.date() == date(2024, 1, 4) for timestamp, _ in bt.equity_curve)
    assert bt.trades[-1].reason == 'end_of_backtest'
    assert bt.trades[-1].execution_cost > 0
    assert bt.equity_curve[-1][1] == pytest.approx(bt.cash)


def test_simultaneous_entries_respect_portfolio_cap():
    ts = pd.date_range('2024-01-03 10:00', periods=8, freq='h').append(
        pd.date_range('2024-01-04 10:00', periods=2, freq='h'))
    bars = pd.DataFrame({'datetime': ts, 'date': ts.date,
                         'close': [110, 109, 108, 107, 106, 105, 110, 111, 112, 113]})
    strategy = IntradayTradingStrategy(
        short_sma=2, long_sma=4, use_slope_ordering=False, use_market_filter=False,
        use_five_year_check=False, use_price_5hr_check=False, take_profit_pct=99)
    bt = IntradayBacktester(strategy=strategy, max_positions=1, use_total_investment_cap=2)
    result = bt.run(['A', 'B'], use_real_data=True, real_data_cache={'A': bars, 'B': bars},
                    real_market_cache=pd.DataFrame(), verbose=False, trade_from=date(2024, 1, 4))
    assert result['buy_trades'] == 1
    assert bt.trades[0].symbol == 'A'


@pytest.mark.parametrize('floor, exit_index, reason', [
    (None, 7, 'take_profit'),
    (0.5, 8, 'sudden_drop'),
])
def test_floor_uses_round_trip_net_profit_without_blocking_risk_exits(floor, exit_index, reason):
    ts = pd.date_range('2024-01-03 10:00', periods=6, freq='h').append(
        pd.date_range('2024-01-04 10:00', periods=5, freq='h'))
    bars = pd.DataFrame({'datetime': ts, 'date': ts.date,
                         'close': [105, 104, 103, 102, 103, 104, 105, 105.8, 87, 88, 89]})
    strat = IntradayTradingStrategy(short_sma=2, long_sma=4, use_dynamic_sma=False,
                         use_slope_ordering=False, use_market_filter=False,
                         use_eod_filter=False, take_profit_pct=0.58)
    bt = IntradayBacktester(strategy=strat, fee_bps=25, slippage_bps=25,
                            net_profit_floor_pct=floor)
    bt.run(['A'], use_real_data=True, real_data_cache={'A': bars},
           real_market_cache=pd.DataFrame(), verbose=False, trade_from=date(2024, 1, 4))
    assert bt.trades[1].timestamp == ts[exit_index]
    assert reason in bt.trades[1].reason.split(',')


def test_volatility_stop_uses_prior_returns_and_is_bounded():
    from backtest_intraday import Position

    strat = IntradayTradingStrategy(vol_lookback=3, vol_multiplier=2, vol_min_pct=0.75, vol_max_pct=3)
    ts = pd.Timestamp('2024-01-03 10:30')
    pos = Position('A', 1, 100, ts)
    calm = strat.calculate_indicators(pd.DataFrame({'close': [100, 100, 100, 100, 98]}))
    busy = strat.calculate_indicators(pd.DataFrame({'close': [100, 110, 100, 105, 98, 96]}))
    assert not strat.check_volatility_stop(pos, calm, 3)  # not enough prior returns
    assert strat.check_volatility_stop(pos, calm, 4)
    assert not strat.check_volatility_stop(pos, busy, 4)
    assert strat.check_volatility_stop(pos, busy, 5)


def test_expanding_windows_cover_all_dates_after_initial_history():
    from backtest_intraday import chronological_windows

    dates = pd.bdate_range('2024-02-01', periods=11).date.tolist()
    windows = list(chronological_windows(dates, 3))
    assert len(windows) == 3
    assert [d for _, test in windows for d in test] == dates[len(windows[0][0]):]
    for train, test in windows:
        assert train == dates[:dates.index(test[0])]
        assert train[-1] < test[0]
    with pytest.raises(ValueError):
        list(chronological_windows(dates[:3], 3))


def test_scoring_does_not_use_same_session_final_market_close():
    from walkforward_intraday import lagged_market_cache

    d1, d2, d3 = pd.bdate_range('2024-02-05', periods=3).date
    raw = {sym: {d1: {'open': 100, 'close': 101}, d2: {'open': 100, 'close': 98},
                 d3: {'open': 100, 'close': 105}} for sym in ('SPY', 'DIA', 'QQQ')}
    result = lagged_market_cache(raw, [d2, d3], IntradayTradingStrategy())
    assert result.date.tolist() == [d2, d3]
    assert result.is_uptrend.tolist() == [True, False]
    assert result.is_major_downtrend.tolist() == [False, True]


def test_cli_requires_usable_market_file_and_keeps_holdout_separate(tmp_path, capsys):
    import json
    from walkforward_intraday import main

    p = tmp_path / 'bars.csv'
    args = ['--data-file', str(p), '--fee-bps', '10', '--slippage-bps', '20',
            '--holdout-days', '2', '--walkforward-windows', '2']
    with pytest.raises(SystemExit, match='2'):
        main(args)
    assert 'error:' in capsys.readouterr().err

    dates = pd.bdate_range('2024-02-01', periods=8)
    prices = [109, 108, 107, 106, 105, 104, 105, 106, 108, 107, 105, 103]
    rows = [{'symbol': sym, 'datetime': f'{d.date()} {9 + j:02}:30:00-05:00',
             'open': 100 if sym != 'A' else px, 'close': 101 if sym != 'A' else px}
            for i, d in enumerate(dates) for j in range(6)
            for px in [prices[(i * 6 + j) % len(prices)]] for sym in ('A', 'SPY', 'DIA', 'QQQ')]
    pd.DataFrame(rows).to_csv(p, index=False)
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(json.dumps({'strategy': {'short_sma': 2, 'long_sma': 4,
                                                 'use_dynamic_sma': False,
                                                 'use_five_year_check': False}}))
    args += ['--baseline-json', str(baseline)]
    main(args)
    result = json.loads(capsys.readouterr().out)
    for row in rows:
        if str(row['datetime'])[:10] >= str(dates[-2].date()):
            row['close'] *= 4
    pd.DataFrame(rows).to_csv(p, index=False)
    main(args)
    changed = json.loads(capsys.readouterr().out)
    assert result['walkforward'] == changed['walkforward']
    assert result['holdout'] != changed['holdout']
    assert result['holdout']['start'] == str(dates[-2].date())
    assert result['holdout']['end'] == str(dates[-1].date())
    candidates = result['holdout']['candidates']
    assert set(candidates) == {'baseline', 'net_floor', 'net_floor_eod_off', 'volatility_stop'}
    assert candidates['baseline']['round_trips'] > 0
    assert candidates['baseline']['execution_cost'] > 0
    assert 'max_drawdown_pct' in candidates['baseline']
