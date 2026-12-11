#!/usr/bin/env python3
"""
Intraday Backtesting Module for RobinhoodBot

This module simulates day trading with hourly data, ACCURATELY matching the real app's
behavior from main.py including:
- SMA crossovers on hourly candles (default 20/50)
- Dynamic SMA adjustment based on market conditions
- Market trend filtering (uptrend/downtrend)
- Profit before EOD selling
- No buying after 1:30pm
- Price > 5 hours ago check
- Slope ordering for buy priority
- Correct sudden drop thresholds (10%/2hr, 15%/1hr)

Usage:
    python backtest_intraday.py --symbols AAPL,MSFT,GOOGL --days 30
    python backtest_intraday.py --sample-data sample_data/ --days 60
"""

import argparse
import json
import math
import os
import sys
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from scipy.stats import linregress

import hashlib
import pickle

import pandas as pd
import numpy as np
import ta as t

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    yf = None


# US Stock Market Holidays (fixed dates and floating holidays)
def get_us_market_holidays(year: int) -> set:
    """
    Returns a set of US stock market holidays for a given year.
    NYSE/NASDAQ are closed on these days.
    """
    from datetime import date
    holidays = set()
    
    # New Year's Day (Jan 1, or observed on nearest weekday)
    new_years = date(year, 1, 1)
    if new_years.weekday() == 5:  # Saturday
        holidays.add(date(year - 1, 12, 31))  # Observed Friday before
    elif new_years.weekday() == 6:  # Sunday
        holidays.add(date(year, 1, 2))  # Observed Monday after
    else:
        holidays.add(new_years)
    
    # Martin Luther King Jr. Day (3rd Monday of January)
    jan_first = date(year, 1, 1)
    days_to_monday = (7 - jan_first.weekday()) % 7
    first_monday = jan_first + timedelta(days=days_to_monday)
    mlk_day = first_monday + timedelta(weeks=2)
    holidays.add(mlk_day)
    
    # Presidents Day (3rd Monday of February)
    feb_first = date(year, 2, 1)
    days_to_monday = (7 - feb_first.weekday()) % 7
    first_monday = feb_first + timedelta(days=days_to_monday)
    presidents_day = first_monday + timedelta(weeks=2)
    holidays.add(presidents_day)
    
    # Good Friday (Friday before Easter Sunday) - approximate calculation
    # Easter calculation (Anonymous Gregorian algorithm)
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    easter = date(year, month, day)
    good_friday = easter - timedelta(days=2)
    holidays.add(good_friday)
    
    # Memorial Day (last Monday of May)
    may_last = date(year, 5, 31)
    days_back = (may_last.weekday() - 0) % 7  # Days back to Monday
    memorial_day = may_last - timedelta(days=days_back)
    holidays.add(memorial_day)
    
    # Juneteenth (June 19, or observed)
    juneteenth = date(year, 6, 19)
    if juneteenth.weekday() == 5:  # Saturday
        holidays.add(date(year, 6, 18))
    elif juneteenth.weekday() == 6:  # Sunday
        holidays.add(date(year, 6, 20))
    else:
        holidays.add(juneteenth)
    
    # Independence Day (July 4, or observed)
    july_fourth = date(year, 7, 4)
    if july_fourth.weekday() == 5:  # Saturday
        holidays.add(date(year, 7, 3))
    elif july_fourth.weekday() == 6:  # Sunday
        holidays.add(date(year, 7, 5))
    else:
        holidays.add(july_fourth)
    
    # Labor Day (1st Monday of September)
    sep_first = date(year, 9, 1)
    days_to_monday = (7 - sep_first.weekday()) % 7
    labor_day = sep_first + timedelta(days=days_to_monday)
    holidays.add(labor_day)
    
    # Thanksgiving Day (4th Thursday of November)
    nov_first = date(year, 11, 1)
    days_to_thursday = (3 - nov_first.weekday()) % 7
    first_thursday = nov_first + timedelta(days=days_to_thursday)
    thanksgiving = first_thursday + timedelta(weeks=3)
    holidays.add(thanksgiving)
    
    # Christmas Day (Dec 25, or observed)
    christmas = date(year, 12, 25)
    if christmas.weekday() == 5:  # Saturday
        holidays.add(date(year, 12, 24))
    elif christmas.weekday() == 6:  # Sunday
        holidays.add(date(year, 12, 26))
    else:
        holidays.add(christmas)
    
    return holidays


def is_trading_day(check_date) -> bool:
    """Check if a date is a valid trading day (not weekend, not holiday)."""
    from datetime import date
    if hasattr(check_date, 'date'):
        check_date = check_date.date()
    elif not isinstance(check_date, date):
        check_date = pd.to_datetime(check_date).date()
    
    # Skip weekends
    if check_date.weekday() >= 5:
        return False
    
    # Skip holidays
    holidays = get_us_market_holidays(check_date.year)
    if check_date in holidays:
        return False
    
    return True


def next_trading_day(current_date) -> 'date':
    """Get the next valid trading day after current_date."""
    from datetime import date
    if hasattr(current_date, 'date'):
        current_date = current_date.date()
    elif not isinstance(current_date, date):
        current_date = pd.to_datetime(current_date).date()
    
    next_day = current_date + timedelta(days=1)
    while not is_trading_day(next_day):
        next_day += timedelta(days=1)
    return next_day


class TradeType(Enum):
    BUY = "buy"
    SELL = "sell"


class MarketCondition(Enum):
    UPTREND = "uptrend"
    DOWNTREND = "downtrend"
    MAJOR_DOWNTREND = "major_downtrend"
    NEUTRAL = "neutral"


class SellReason(Enum):
    DEATH_CROSS = "death_cross"
    STOP_LOSS = "stop_loss"
    VOLATILITY_STOP = "volatility_stop"
    TRAILING_STOP = "trailing_stop"
    TAKE_PROFIT = "take_profit"
    SUDDEN_DROP = "sudden_drop"
    PROFIT_BEFORE_EOD = "profit_before_eod"  # NEW: matches main.py
    END_OF_DAY = "end_of_day"
    END_OF_BACKTEST = "end_of_backtest"


@dataclass
class Trade:
    """Represents a single trade"""
    symbol: str
    trade_type: TradeType
    price: float
    shares: float
    timestamp: datetime
    reason: str
    total_value: float = 0.0
    market_condition: str = ""  # NEW: track market state at trade time
    execution_cost: float = 0.0
    
    def __post_init__(self):
        self.total_value = self.price * self.shares


@dataclass
class Position:
    """Represents an open position"""
    symbol: str
    shares: float
    avg_buy_price: float
    buy_timestamp: datetime
    total_cost: float = 0.0
    traded_today: bool = False  # NEW: for dynamic SMA adjustment
    took_profit_today: bool = False  # NEW: for dynamic SMA adjustment
    high_water_mark: float = 0.0  # Tracks highest price since buy (for trailing stop)
    
    def __post_init__(self):
        self.total_cost = self.shares * self.avg_buy_price
        if self.high_water_mark == 0.0:
            self.high_water_mark = self.avg_buy_price
    
    def current_value(self, current_price: float) -> float:
        return self.shares * current_price
    
    def profit_loss(self, current_price: float) -> float:
        return self.current_value(current_price) - self.total_cost
    
    def profit_loss_pct(self, current_price: float) -> float:
        if self.total_cost == 0:
            return 0
        return ((current_price - self.avg_buy_price) / self.avg_buy_price) * 100


@dataclass
class DailyStats:
    """Track daily trading statistics"""
    date: datetime
    trades_count: int = 0
    buys: int = 0
    sells: int = 0
    profit_loss: float = 0.0
    start_equity: float = 0.0
    end_equity: float = 0.0
    winning_trades: int = 0
    losing_trades: int = 0
    market_condition: str = ""  # NEW: track market trend for the day


# ============================================================================
# Real market data via yfinance (replaces synthetic generators)
# ============================================================================

REAL_DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), '.yfinance_cache')

# Circuit breaker: stop hitting Yahoo after repeated failures (e.g. rate limiting)
_yahoo_consecutive_failures = 0
_YAHOO_CIRCUIT_BREAKER_THRESHOLD = 5  # trip after this many consecutive failures


def _get_cache_path(key: str) -> str:
    """Get cache file path for a given key."""
    os.makedirs(REAL_DATA_CACHE_DIR, exist_ok=True)
    safe_key = hashlib.md5(key.encode()).hexdigest()
    return os.path.join(REAL_DATA_CACHE_DIR, f"{safe_key}.pkl")


def _cache_is_fresh(cache_path: str, max_age_hours: int = 12) -> bool:
    """Check if cache file exists and is fresh enough."""
    if not os.path.exists(cache_path):
        return False
    age = datetime.now().timestamp() - os.path.getmtime(cache_path)
    return age < max_age_hours * 3600


def _load_stale_cache(cache_path: str):
    """Try to load a cache file regardless of age. Returns None if no valid cache exists."""
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    except (EOFError, pickle.UnpicklingError, OSError):
        try:
            os.remove(cache_path)
        except OSError:
            pass
        return None


def download_real_data(
    symbol: str,
    days: int,
    cache_max_age_hours: int = 12
) -> pd.DataFrame:
    """
    Download real hourly OHLCV data from Yahoo Finance via yfinance.
    
    Yahoo provides up to 730 days of hourly data. Data is cached to disk
    to avoid re-downloading during optimizer runs.
    
    Returns DataFrame with columns: datetime, date, hour, open, high, low, close, volume
    (same schema as generate_golden_cross_intraday / generate_intraday_data)
    """
    if not YFINANCE_AVAILABLE:
        raise ImportError("yfinance is required for real data. Install with: pip install yfinance")
    
    # Need extra days for SMA warmup + weekends/holidays (roughly 1.5x trading days)
    calendar_days = int((days + 60) * 1.5)
    calendar_days = min(calendar_days, 729)  # yfinance hourly limit
    
    cache_key = f"stock_{symbol}_{calendar_days}"
    cache_path = _get_cache_path(cache_key)
    
    if _cache_is_fresh(cache_path, cache_max_age_hours):
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError):
            try:
                os.remove(cache_path)
            except OSError:
                pass
    
    # Circuit breaker: if Yahoo has been failing repeatedly, don't keep hammering them
    global _yahoo_consecutive_failures
    if _yahoo_consecutive_failures >= _YAHOO_CIRCUIT_BREAKER_THRESHOLD:
        stale = _load_stale_cache(cache_path)
        if stale is not None:
            print(f"  ⚠️  Yahoo circuit breaker open ({_yahoo_consecutive_failures} failures). Using stale cache for {symbol}.")
            return stale
        raise ValueError(f"Yahoo API circuit breaker open ({_yahoo_consecutive_failures} consecutive failures). "
                         f"No cached data for {symbol}.")
    
    # Download hourly data (retry once on transient Yahoo API failures)
    ticker = yf.Ticker(symbol)
    df_raw = None
    for attempt in range(2):
        try:
            df_raw = ticker.history(period=f"{calendar_days}d", interval="1h")
            if df_raw is not None and not df_raw.empty:
                _yahoo_consecutive_failures = 0  # reset on success
                break
        except (TypeError, KeyError):
            if attempt == 0:
                import time as _time
                _time.sleep(1)
    
    if df_raw is None or df_raw.empty:
        _yahoo_consecutive_failures += 1
        # Fall back to stale cache if available
        stale = _load_stale_cache(cache_path)
        if stale is not None:
            print(f"  ⚠️  Yahoo API failed for {symbol}. Using stale cache ({_yahoo_consecutive_failures} consecutive failures).")
            return stale
        raise ValueError(f"No data returned for {symbol}. Symbol may be invalid or delisted.")
    
    # Convert to our expected format
    trading_hours = [9, 10, 11, 12, 13, 14, 15]
    rows = []
    for idx, row in df_raw.iterrows():
        ts = idx.to_pydatetime()
        # Handle timezone-aware timestamps
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
        
        hour = ts.hour
        if hour not in trading_hours:
            continue
        
        rows.append({
            'datetime': ts.replace(minute=30, second=0, microsecond=0),
            'date': ts.date(),
            'hour': hour,
            'open': round(row['Open'], 2),
            'high': round(row['High'], 2),
            'low': round(row['Low'], 2),
            'close': round(row['Close'], 2),
            'volume': int(row['Volume'])
        })
    
    if not rows:
        raise ValueError(f"No trading-hours data found for {symbol} after filtering.")
    
    result = pd.DataFrame(rows)
    
    # Cache to disk
    with open(cache_path, 'wb') as f:
        pickle.dump(result, f)
    
    return result


def download_raw_market_index_data(
    days: int,
    cache_max_age_hours: int = 12
) -> dict:
    """
    Download raw market index OHLC data (SPY, DIA, QQQ) from Yahoo Finance.
    This is threshold-independent and can be cached once and reused
    across genes with different market trend parameters.
    
    Returns dict: {symbol: {date: {'open': float, 'close': float}}}
    """
    if not YFINANCE_AVAILABLE:
        raise ImportError("yfinance is required for real data. Install with: pip install yfinance")
    
    calendar_days = int((days + 60) * 1.5)
    calendar_days = min(calendar_days, 729)
    
    cache_key = f"raw_market_index_{calendar_days}"
    cache_path = _get_cache_path(cache_key)
    
    if _cache_is_fresh(cache_path, cache_max_age_hours):
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError):
            try:
                os.remove(cache_path)
            except OSError:
                pass
    
    # Circuit breaker: if Yahoo has been failing repeatedly, use stale cache
    global _yahoo_consecutive_failures
    if _yahoo_consecutive_failures >= _YAHOO_CIRCUIT_BREAKER_THRESHOLD:
        stale = _load_stale_cache(cache_path)
        if stale is not None:
            print(f"  ⚠️  Yahoo circuit breaker open ({_yahoo_consecutive_failures} failures). Using stale cache for market index data.")
            return stale
        raise ValueError(f"Yahoo API circuit breaker open ({_yahoo_consecutive_failures} consecutive failures). "
                         f"No cached market index data.")
    
    indices = ['SPY', 'DIA', 'QQQ']
    daily_data = {}
    
    for idx_symbol in indices:
        ticker = yf.Ticker(idx_symbol)
        df_raw = None
        for attempt in range(2):
            try:
                df_raw = ticker.history(period=f"{calendar_days}d", interval="1d")
                if df_raw is not None and not df_raw.empty:
                    _yahoo_consecutive_failures = 0
                    break
            except (TypeError, KeyError):
                if attempt == 0:
                    import time as _time
                    _time.sleep(1)
        if df_raw is None or df_raw.empty:
            _yahoo_consecutive_failures += 1
            # Fall back to stale cache for the whole index set
            stale = _load_stale_cache(cache_path)
            if stale is not None:
                print(f"  ⚠️  Yahoo API failed for {idx_symbol}. Using stale cache for market index data ({_yahoo_consecutive_failures} consecutive failures).")
                return stale
            raise ValueError(f"No market data returned for {idx_symbol}")
        
        records = {}
        for ts_idx, row in df_raw.iterrows():
            dt = ts_idx.to_pydatetime()
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            d = dt.date()
            records[d] = {'open': row['Open'], 'close': row['Close']}
        daily_data[idx_symbol] = records
    
    # Cache raw data
    with open(cache_path, 'wb') as f:
        pickle.dump(daily_data, f)
    
    return daily_data


def chronological_windows(dates, windows):
    """Divide ordered unique sessions into initial history and expanding evaluations."""
    if windows < 1 or len(dates) < windows + 1:
        raise ValueError('Need at least one initial session and one per walk-forward window')
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError('Sessions must be unique and strictly increasing')
    size, remainder = divmod(len(dates), windows + 1)
    start = size
    for i in range(windows):
        end = start + size + (i < remainder)
        yield dates[:start], dates[start:end]
        start = end


def compute_market_conditions(
    raw_index_data: dict,
    uptrend_threshold_pct: float = 0.1,
    major_downtrend_threshold_pct: float = 1.0,
    use_momentum_check: bool = True
) -> pd.DataFrame:
    """
    Compute market conditions from raw index OHLC data.
    Pure computation - no network calls.
    
    Args:
        raw_index_data: dict from download_raw_market_index_data()
        uptrend_threshold_pct: min % above day open for uptrend
        major_downtrend_threshold_pct: min % below week open for major downtrend
        use_momentum_check: check if market is recovering
        
    Returns DataFrame with columns: date, market_open, market_close, week_start,
    is_uptrend, is_major_downtrend, market_condition
    """
    indices = ['SPY', 'DIA', 'QQQ']
    
    # Find common dates across all indices
    common_dates = sorted(
        set.intersection(*[set(raw_index_data[idx].keys()) for idx in indices])
    )
    
    if not common_dates:
        raise ValueError("No overlapping dates found across market indices")
    
    rows = []
    week_start_prices = {idx: None for idx in indices}
    
    for d in common_dates:
        if d.weekday() == 0:
            for idx in indices:
                week_start_prices[idx] = raw_index_data[idx][d]['open']
        
        for idx in indices:
            if week_start_prices[idx] is None:
                week_start_prices[idx] = raw_index_data[idx][d]['open']
        
        uptrend_votes = 0
        for idx in indices:
            rec = raw_index_data[idx][d]
            pct_change = (rec['close'] - rec['open']) / rec['open'] * 100
            if pct_change >= uptrend_threshold_pct:
                uptrend_votes += 1
        is_uptrend = uptrend_votes >= 2
        
        downtrend_votes = 0
        for idx in indices:
            close = raw_index_data[idx][d]['close']
            ws = week_start_prices[idx]
            if ws and ws > 0:
                week_pct = (close - ws) / ws * 100
                if week_pct <= -major_downtrend_threshold_pct:
                    downtrend_votes += 1
        is_major_downtrend = downtrend_votes >= 2
        
        if use_momentum_check and is_major_downtrend:
            recovering_votes = 0
            for idx in indices:
                rec = raw_index_data[idx][d]
                if rec['close'] > rec['open']:
                    recovering_votes += 1
            if recovering_votes >= 2:
                is_major_downtrend = False
        
        spy = raw_index_data['SPY'][d]
        rows.append({
            'date': d,
            'market_open': round(spy['open'], 2),
            'market_close': round(spy['close'], 2),
            'week_start': round(week_start_prices['SPY'], 2),
            'is_uptrend': is_uptrend,
            'is_major_downtrend': is_major_downtrend,
            'market_condition': (
                MarketCondition.MAJOR_DOWNTREND.value if is_major_downtrend else
                MarketCondition.UPTREND.value if is_uptrend else
                MarketCondition.DOWNTREND.value
            )
        })
    
    return pd.DataFrame(rows)


def download_real_market_data(
    days: int,
    uptrend_threshold_pct: float = 0.1,
    major_downtrend_threshold_pct: float = 1.0,
    use_momentum_check: bool = True,
    cache_max_age_hours: int = 12
) -> pd.DataFrame:
    """
    Download real market index data (SPY, DIA, QQQ) from Yahoo Finance
    and compute market conditions matching main.py logic.
    
    main.py checks:
    - is_market_in_uptrend(): today's change >= uptrend_threshold_pct for 2+ of 3 indices
    - is_market_in_major_downtrend(): week change <= -major_downtrend_threshold_pct for 2+ of 3 indices
    
    Returns DataFrame with columns: date, market_open, market_close, week_start,
    is_uptrend, is_major_downtrend, market_condition
    (same schema as generate_market_data)
    """
    # Download raw data (cached, threshold-independent)
    raw_data = download_raw_market_index_data(days, cache_max_age_hours)
    
    # Compute conditions with the specified thresholds
    return compute_market_conditions(
        raw_data,
        uptrend_threshold_pct=uptrend_threshold_pct,
        major_downtrend_threshold_pct=major_downtrend_threshold_pct,
        use_momentum_check=use_momentum_check
    )


def generate_market_data(
    start_date: datetime,
    days: int,
    seed: int = None,
    uptrend_threshold_pct: float = 0.1,
    major_downtrend_threshold_pct: float = 1.0,
    use_momentum_check: bool = True
) -> pd.DataFrame:
    """
    Generate synthetic market index data (like SPY/DIA/NDAQ).
    
    This simulates the overall market conditions that main.py checks via:
    - is_market_in_uptrend(): Today's change >= uptrend_threshold_pct for 2+ of 3 indices
    - is_market_in_major_downtrend(): Week change <= -major_downtrend_threshold_pct for 2+ of 3 indices
    - Momentum check: if market is recovering (was lower earlier), don't flag as downtrend
    
    Returns DataFrame with daily market conditions.
    """
    if seed is not None:
        np.random.seed(seed + 999)  # Different seed for market data
    
    data = []
    current_date = start_date
    
    # Track weekly opens for major downtrend detection
    week_start_price = 100.0
    market_price = 100.0
    
    for day in range(days + 60):  # Extra days for warmup
        # Skip weekends and holidays
        while not is_trading_day(current_date):
            current_date += timedelta(days=1)
        
        # Reset week start on Monday
        if current_date.weekday() == 0:
            week_start_price = market_price
        
        # Market tends to be more trendy - periods of up and down
        cycle_period = 15  # 15 day cycles
        cycle_day = day % cycle_period
        
        if cycle_day < 4:
            # Market uptrend period
            daily_return = np.random.normal(0.005, 0.01)
            intraday_bias = 0.6  # 60% chance of up day
        elif cycle_day < 8:
            # Consolidation
            daily_return = np.random.normal(0.0, 0.008)
            intraday_bias = 0.5
        elif cycle_day < 12:
            # Market downtrend period  
            daily_return = np.random.normal(-0.004, 0.012)
            intraday_bias = 0.35
        else:
            # Recovery
            daily_return = np.random.normal(0.002, 0.009)
            intraday_bias = 0.55
        
        open_price = market_price
        close_price = market_price * (1 + daily_return)
        
        # Simulate intraday: is close > open? (for is_market_in_uptrend)
        intraday_up = np.random.random() < intraday_bias
        if intraday_up:
            # Force close > open
            if close_price < open_price:
                close_price = open_price * (1 + abs(daily_return))
        else:
            # Force close < open  
            if close_price > open_price:
                close_price = open_price * (1 - abs(daily_return))
        
        # is_market_in_uptrend: today's change >= uptrend_threshold_pct
        intraday_pct_change = (close_price - open_price) / open_price * 100
        is_uptrend = intraday_pct_change >= uptrend_threshold_pct
        
        # is_market_in_major_downtrend: week change <= -major_downtrend_threshold_pct
        week_pct_change = (close_price - week_start_price) / week_start_price * 100
        is_major_downtrend = week_pct_change <= -major_downtrend_threshold_pct
        
        # Momentum check: simulate that recovering markets aren't flagged
        # If momentum check enabled and market was lower mid-day, it's recovering
        if use_momentum_check and is_major_downtrend:
            # Simulate momentum: ~30% chance the market is recovering even if below threshold
            recovering = np.random.random() < 0.3
            if recovering:
                is_major_downtrend = False
        
        data.append({
            'date': current_date.date(),
            'market_open': round(open_price, 2),
            'market_close': round(close_price, 2),
            'week_start': round(week_start_price, 2),
            'is_uptrend': is_uptrend,
            'is_major_downtrend': is_major_downtrend,
            'market_condition': (
                MarketCondition.MAJOR_DOWNTREND.value if is_major_downtrend else
                MarketCondition.UPTREND.value if is_uptrend else
                MarketCondition.DOWNTREND.value
            )
        })
        
        market_price = close_price
        current_date += timedelta(days=1)
    
    return pd.DataFrame(data)


def generate_intraday_data(
    symbol: str,
    start_date: datetime,
    days: int,
    initial_price: float = 100.0,
    hourly_volatility: float = 0.005,  # 0.5% per hour typical
    daily_drift: float = 0.0001,
    avg_hourly_volume: int = 100000,
    seed: int = None
) -> pd.DataFrame:
    """
    Generate synthetic intraday (hourly) stock data.
    
    Trading hours: 9:30 AM - 4:00 PM = 7 hours per day (we'll use 7 hourly candles)
    
    Returns DataFrame with: datetime, open, high, low, close, volume
    """
    if seed is not None:
        np.random.seed(seed)
    
    data = []
    current_price = initial_price
    current_date = start_date
    
    trading_hours = [9, 10, 11, 12, 13, 14, 15]  # 9am to 3pm (close at 4pm)
    
    for day in range(days):
        # Skip weekends and holidays
        while not is_trading_day(current_date):
            current_date += timedelta(days=1)
        
        # Daily trend (some days up, some down)
        daily_trend = np.random.normal(daily_drift, 0.005)
        
        for hour in trading_hours:
            timestamp = current_date.replace(hour=hour, minute=30, second=0)
            
            # Hourly price movement
            hourly_return = np.random.normal(daily_trend / len(trading_hours), hourly_volatility)
            
            open_price = current_price
            close_price = open_price * (1 + hourly_return)
            
            # Generate high/low
            intra_hour_vol = abs(hourly_return) * 0.5
            high = max(open_price, close_price) * (1 + np.random.uniform(0, intra_hour_vol))
            low = min(open_price, close_price) * (1 - np.random.uniform(0, intra_hour_vol))
            
            # Volume varies by hour (higher at open and close)
            hour_idx = trading_hours.index(hour)
            if hour_idx == 0 or hour_idx == len(trading_hours) - 1:
                volume_mult = np.random.uniform(1.5, 2.5)
            else:
                volume_mult = np.random.uniform(0.7, 1.3)
            volume = int(avg_hourly_volume * volume_mult)
            
            data.append({
                'datetime': timestamp,
                'date': current_date.date(),
                'hour': hour,
                'open': round(max(0.01, open_price), 2),
                'high': round(max(0.01, high), 2),
                'low': round(max(0.01, low), 2),
                'close': round(max(0.01, close_price), 2),
                'volume': volume
            })
            
            current_price = close_price
        
        current_date += timedelta(days=1)
    
    return pd.DataFrame(data)


def generate_golden_cross_intraday(
    symbol: str,
    start_date: datetime,
    days: int,
    initial_price: float = 100.0,
    seed: int = None
) -> pd.DataFrame:
    """
    Generate intraday data that creates golden cross opportunities.
    Pattern: slight downtrend -> consolidation -> uptrend with cross -> pullback -> repeat
    """
    if seed is not None:
        np.random.seed(seed)
    
    all_data = []
    current_price = initial_price
    current_date = start_date
    
    trading_hours = [9, 10, 11, 12, 13, 14, 15]
    days_generated = 0
    cycle_day = 0
    
    while days_generated < days:
        # Skip weekends and holidays
        while not is_trading_day(current_date):
            current_date += timedelta(days=1)
        
        # Cycle: 5 days down, 3 days flat, 7 days up, 5 days profit-taking
        cycle_length = 20
        cycle_day = days_generated % cycle_length
        
        if cycle_day < 5:
            # Downtrend phase
            daily_trend = np.random.uniform(-0.008, -0.002)
            hourly_vol = 0.004
        elif cycle_day < 8:
            # Consolidation
            daily_trend = np.random.uniform(-0.002, 0.002)
            hourly_vol = 0.003
        elif cycle_day < 15:
            # Uptrend (golden cross forms here)
            daily_trend = np.random.uniform(0.003, 0.012)
            hourly_vol = 0.005
        else:
            # Profit-taking / mild pullback
            daily_trend = np.random.uniform(-0.004, 0.002)
            hourly_vol = 0.004
        
        for hour in trading_hours:
            timestamp = current_date.replace(hour=hour, minute=30, second=0)
            
            hourly_return = np.random.normal(daily_trend / len(trading_hours), hourly_vol)
            
            open_price = current_price
            close_price = open_price * (1 + hourly_return)
            
            intra_vol = abs(hourly_return) * 0.5
            high = max(open_price, close_price) * (1 + np.random.uniform(0, intra_vol))
            low = min(open_price, close_price) * (1 - np.random.uniform(0, intra_vol))
            
            hour_idx = trading_hours.index(hour)
            if hour_idx == 0 or hour_idx == len(trading_hours) - 1:
                volume = int(150000 * np.random.uniform(1.5, 2.5))
            else:
                volume = int(150000 * np.random.uniform(0.7, 1.3))
            
            all_data.append({
                'datetime': timestamp,
                'date': current_date.date(),
                'hour': hour,
                'open': round(max(0.01, open_price), 2),
                'high': round(max(0.01, high), 2),
                'low': round(max(0.01, low), 2),
                'close': round(max(0.01, close_price), 2),
                'volume': volume
            })
            
            current_price = close_price
        
        current_date += timedelta(days=1)
        days_generated += 1
    
    return pd.DataFrame(all_data)


class IntradayTradingStrategy:
    """
    Day trading strategy using hourly SMA crossovers.
    
    ACCURATELY matches main.py behavior:
    - Uses SMA(20/50) on hourly data (not daily!)
    - Dynamic SMA adjustment: n1=14 in downtrend, n1=5/n2=7 if take_profit+traded_today
    - Market trend filtering (must be uptrend to buy)
    - No buying after 1:30pm (EOD inflection protection)
    - Price must be > price 5 hours ago
    - profit_before_eod: sell profitable positions after 1:30pm
    - Sudden drop: 10% in 2hr OR 15% in 1hr (matching main.py)
    """
    
    def __init__(
        self,
        short_sma: int = 20,  # 20 hours ≈ ~3 trading days
        long_sma: int = 50,   # 50 hours ≈ ~7 trading days
        golden_cross_buy_days: int = 2,  # Look back N trading days for cross (1 day = 7 hourly bars, matches main.py)
        # Dynamic SMA parameters (used when use_dynamic_sma=True)
        short_sma_downtrend: int = 14,  # Used when market not in uptrend
        short_sma_take_profit: int = 5,  # Used after take profit (only if balance < $25k PDT limit)
        long_sma_take_profit: int = 7,   # Used after take profit (only if balance < $25k PDT limit)
        stop_loss_pct: float = 5.0,
        take_profit_pct: float = 0.70,
        use_stop_loss: bool = True,
        use_trailing_stop: bool = False,
        trailing_stop_pct: float = 3.0,
        trailing_stop_floor_pct: float = 1.0,
        close_at_eod: bool = False,
        # NEW: Main.py matching parameters
        use_market_filter: bool = True,  # Require market uptrend to buy
        use_eod_filter: bool = True,  # No buying after 1:30pm
        use_profit_before_eod: bool = True,  # Sell profitable positions after 1:30pm
        use_price_5hr_check: bool = True,  # Price must be > 5hr ago
        use_price_cross_check: bool = True,  # Price must be > price at golden cross
        use_dynamic_sma: bool = True,  # Adjust SMA based on conditions
        use_slope_ordering: bool = True,  # Prioritize by price slope
        use_price_cap: bool = True,  # Max price filter
        price_cap_value: float = 2100.0,
        slope_threshold: float = 0.0008,  # Min slope to consider (from main.py order_symbols_by_slope)
        account_balance: float = 30000.0,  # For PDT rule check ($25k+ exempt from day trade limits)
        # Market trend detection thresholds
        uptrend_threshold_pct: float = 0.1,  # Min % above open to count as uptrend
        major_downtrend_threshold_pct: float = 1.0,  # Min % below week open for major downtrend
        use_momentum_check: bool = True,  # Check if market is recovering vs still falling
        use_five_year_check: bool = True,  # Reject stocks that haven't risen over available history
        *,
        vol_lookback: Optional[int] = None,
        vol_multiplier: float = 2.0,
        vol_min_pct: float = 0.75,
        vol_max_pct: float = 3.0,
    ):
        if vol_lookback is not None and not (
            vol_lookback >= 2 and 0 < vol_multiplier < math.inf
            and 0 < vol_min_pct <= vol_max_pct < 100
        ):
            raise ValueError('Invalid volatility stop parameters')
        self.vol_lookback = vol_lookback
        self.vol_multiplier = vol_multiplier
        self.vol_min_pct = vol_min_pct
        self.vol_max_pct = vol_max_pct
        self.short_sma = short_sma
        self.long_sma = long_sma
        self.golden_cross_buy_days = golden_cross_buy_days
        # Dynamic SMA parameters
        self.short_sma_downtrend = short_sma_downtrend
        self.short_sma_take_profit = short_sma_take_profit
        self.long_sma_take_profit = long_sma_take_profit
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.use_stop_loss = use_stop_loss
        self.use_trailing_stop = use_trailing_stop
        self.trailing_stop_pct = trailing_stop_pct
        self.trailing_stop_floor_pct = trailing_stop_floor_pct
        self.close_at_eod = close_at_eod
        
        # Main.py matching features
        self.use_market_filter = use_market_filter
        self.use_eod_filter = use_eod_filter
        self.use_profit_before_eod = use_profit_before_eod
        self.use_price_5hr_check = use_price_5hr_check
        self.use_price_cross_check = use_price_cross_check
        self.use_dynamic_sma = use_dynamic_sma
        self.use_slope_ordering = use_slope_ordering
        self.use_price_cap = use_price_cap
        self.price_cap_value = price_cap_value
        self.slope_threshold = slope_threshold
        self.account_balance = account_balance
        # Market trend detection
        self.uptrend_threshold_pct = uptrend_threshold_pct
        self.major_downtrend_threshold_pct = major_downtrend_threshold_pct
        self.use_momentum_check = use_momentum_check
        self.use_five_year_check = use_five_year_check
    
    def get_dynamic_sma_periods(
        self,
        market_in_downtrend: bool,
        took_profit_today: bool,
        traded_today: bool
    ) -> Tuple[int, int]:
        """
        Get dynamic SMA periods based on market conditions.
        
        Matches main.py logic:
        - Default: n1=short_sma, n2=long_sma
        - If market in downtrend (not uptrend): n1=short_sma_downtrend
        - If took_profit AND traded_today AND balance < $25k: n1=short_sma_take_profit, n2=long_sma_take_profit
          (PDT rule only applies to accounts under $25k)
        """
        if not self.use_dynamic_sma:
            return self.short_sma, self.long_sma
        
        n1, n2 = self.short_sma, self.long_sma
        
        # PDT rule: Day trade limits only apply if account balance < $25,000
        # If balance >= $25k, we don't need to use aggressive SMAs to avoid day trades
        pdt_applies = self.account_balance < 25000
        
        if took_profit_today and traded_today and pdt_applies:
            # More aggressive after taking profit (to avoid day trade limits)
            # Only applies if under PDT threshold
            n1, n2 = self.short_sma_take_profit, self.long_sma_take_profit
        elif market_in_downtrend:
            # More conservative in downtrend
            n1 = self.short_sma_downtrend
        
        return n1, n2
    
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate SMA indicators on hourly data"""
        df = df.copy()
        df['sma_short'] = df['close'].rolling(window=self.short_sma, min_periods=self.short_sma).mean()
        df['sma_long'] = df['close'].rolling(window=self.long_sma, min_periods=self.long_sma).mean()
        df['sma_diff'] = df['sma_short'] - df['sma_long']
        df['sma_diff_prev'] = df['sma_diff'].shift(1)
        
        # Also calculate alternative SMA for downtrend
        df['sma_short_downtrend'] = df['close'].rolling(window=self.short_sma_downtrend, min_periods=self.short_sma_downtrend).mean()
        
        # And aggressive SMA for post-profit (only used if balance < $25k PDT limit)
        df['sma_short_take_profit'] = df['close'].rolling(window=self.short_sma_take_profit, min_periods=self.short_sma_take_profit).mean()
        df['sma_long_take_profit'] = df['close'].rolling(window=self.long_sma_take_profit, min_periods=self.long_sma_take_profit).mean()
        
        # Optimization 3: Pre-compute rolling slope column so calculate_slope()
        # can do a simple column lookup instead of calling linregress() per bar.
        lookback = 7  # default lookback_hours used in calculate_slope
        close = df['close']
        if self.vol_lookback is not None:
            df['_prior_vol_pct'] = close.pct_change().rolling(self.vol_lookback).std(ddof=0).shift(1) * 100
        slopes = np.full(len(df), 0.0)
        # Scale x-axis by 12 to match 5-minute granularity (see calculate_slope docs)
        x = np.arange(lookback + 1) * 12
        x_mean = x.mean()
        x_var = ((x - x_mean) ** 2).sum()
        for i in range(lookback, len(df)):
            y = close.iloc[i - lookback:i + 1].values
            slopes[i] = ((x - x_mean) * (y - y.mean())).sum() / x_var
        df['_slope'] = slopes
        
        return df
    
    def calculate_slope(self, df: pd.DataFrame, current_idx: int, lookback_hours: int = 7) -> float:
        """
        Calculate price slope for the current trading day.
        
        main.py uses order_symbols_by_slope() with 5-minute bars over span='day'
        (~78 data points per full trading day, 6.5 market hours * 12 bars/hour).
        We have hourly data, so a 7-hour lookback gives ~7 data points for one
        trading day.  To better approximate 5-minute granularity we normalise
        the slope by scaling the x-axis: with 5-min bars the x values run
        0..~78, while with hourly bars they run 0..7.  We therefore multiply
        x by 12 (there are 12 five-minute intervals per hour) so that the
        resulting slope magnitude is comparable to main.py's.
        
        Optimization: when lookback_hours == 7 (the default used in the hot loop)
        and the DataFrame has a pre-computed '_slope' column, use it directly
        instead of calling linregress().
        """
        if current_idx < lookback_hours:
            return 0.0
        
        # Use pre-computed column when available and lookback matches
        if lookback_hours == 7 and '_slope' in df.columns:
            return float(df.iloc[current_idx]['_slope'])
        
        start_idx = max(0, current_idx - lookback_hours)
        prices = df.iloc[start_idx:current_idx + 1]['close'].values
        
        if len(prices) < 2:
            return 0.0
        
        # Scale x-axis to approximate 5-minute granularity (12 five-min bars per hour)
        x = np.arange(len(prices)) * 12
        try:
            result = linregress(x, prices)
            return result.slope
        except:
            return 0.0
    
    def is_eod(self, timestamp: datetime) -> bool:
        """
        Check if it's End of Day (EOD) - after 1:30pm.
        
        Matches main.py is_eod():
        - Returns True if time >= 13:30 and < 16:00
        - No buying after 1:30pm due to EOD price inflection
        """
        return 13 <= timestamp.hour < 16 and (timestamp.hour > 13 or timestamp.minute >= 30)
    
    def check_five_year(self, df: pd.DataFrame, current_idx: int) -> bool:
        """
        Simulate main.py's five_year_check() for synthetic data.
        
        main.py rejects stocks whose current price is below their price 5 years ago,
        filtering out fundamentally declining stocks. With synthetic backtest data
        we don't have 5 years of history, so we approximate by checking whether the
        stock's current price is higher than its price at the start of the dataset.
        
        Returns:
            True if the stock passes (price has risen), False if it should be rejected.
        """
        if not self.use_five_year_check:
            return True
        
        # Find the first valid (non-NaN) close price in the dataset
        first_valid = df['close'].first_valid_index()
        if first_valid is None:
            return False
        
        first_price = df.loc[first_valid, 'close']
        current_price = df.iloc[current_idx]['close']
        
        return current_price >= first_price

    def check_profit_before_eod(
        self,
        position: Position,
        current_price: float,
        timestamp: datetime
    ) -> bool:
        """
        Check if we should sell for profit before EOD.
        
        Matches main.py profit_before_eod():
        - If it's EOD time (after 1:30pm) AND position is profitable, sell
        - This captures gains before EOD price fluctuations
        """
        if not self.use_profit_before_eod:
            return False
        
        if not self.is_eod(timestamp):
            return False
        
        # Check if position is profitable
        pnl_pct = position.profit_loss_pct(current_price)
        return pnl_pct > 0
    
    def check_price_higher_than_5hr_ago(
        self,
        df: pd.DataFrame,
        current_idx: int
    ) -> bool:
        """
        Check if current price > price 5 hours ago.
        
        Matches main.py buy condition: cross[2] > cross[3]
        where cross[3] is price 5 hours ago
        """
        if not self.use_price_5hr_check:
            return True
        
        if current_idx < 5:
            return False
        
        current_price = df.iloc[current_idx]['close']
        price_5hr_ago = df.iloc[current_idx - 5]['close']
        
        return current_price > price_5hr_ago
    
    def check_golden_cross(
        self,
        df: pd.DataFrame,
        current_idx: int,
        lookback_days: int = None,
        n1: int = None,
        n2: int = None
    ) -> Tuple[bool, Optional[float], Optional[float]]:
        """
        Check if a golden cross occurred within lookback_days trading days.
        Each "day" = 7 hourly bars (6.5 market hours, rounded up). Weekends/holidays
        already excluded from the hourly data. Golden cross = short SMA crosses above long SMA.
        
        Returns:
            (is_golden_cross, cross_price, price_5hr_ago)
        """
        if lookback_days is None:
            lookback_days = self.golden_cross_buy_days
        
        if n1 is None:
            n1 = self.short_sma
        if n2 is None:
            n2 = self.long_sma
        
        if current_idx < max(n1, n2):
            return False, None, None
        
        if current_idx >= len(df):
            return False, None, None
        
        # Get SMA columns based on periods
        if n1 == self.short_sma_downtrend and n2 == self.long_sma:
            sma_short_col = 'sma_short_downtrend'
            sma_long_col = 'sma_long'
        elif n1 == self.short_sma_take_profit and n2 == self.long_sma_take_profit:
            sma_short_col = 'sma_short_take_profit'
            sma_long_col = 'sma_long_take_profit'
        else:
            sma_short_col = 'sma_short'
            sma_long_col = 'sma_long'
        
        # Current state: short must be above long
        current_row = df.iloc[current_idx]
        if pd.isna(current_row.get(sma_short_col)) or pd.isna(current_row.get(sma_long_col)):
            return False, None, None
        
        if current_row[sma_short_col] <= current_row[sma_long_col]:
            return False, None, None
        
        # Rolling trading day(s): count hourly bars instead of calendar dates.
        # Since the data only contains regular market hours, weekends and
        # holidays are automatically excluded. Each "day" = 7 hourly bars
        # (6.5 market hours, rounded up). Matches main.py get_last_crossing().
        max_trading_hours = lookback_days * 7
        trading_hours_checked = 0
        i = current_idx - 1
        
        while i >= 0 and trading_hours_checked <= max_trading_hours:
            trading_hours_checked += 1
            
            if i > 0:
                prev_row = df.iloc[i - 1]
                curr_row = df.iloc[i]
                
                if not pd.isna(prev_row.get(sma_short_col)) and not pd.isna(prev_row.get(sma_long_col)) and \
                   not pd.isna(curr_row.get(sma_short_col)) and not pd.isna(curr_row.get(sma_long_col)):
                    # Cross: prev short <= prev long AND curr short > curr long
                    if prev_row[sma_short_col] <= prev_row[sma_long_col] and curr_row[sma_short_col] > curr_row[sma_long_col]:
                        cross_price = curr_row['close']
                        current_price = df.iloc[current_idx]['close']
                        
                        # Get price 5 hours ago
                        price_5hr_ago = df.iloc[max(0, current_idx - 5)]['close'] if current_idx >= 5 else current_price
                        
                        # Only buy if price is still rising (current > cross price)
                        # Strict > matches main.py: float(cross[2]) > float(cross[1])
                        if not self.use_price_cross_check or current_price > cross_price:
                            return True, cross_price, price_5hr_ago
            
            i -= 1
        
        return False, None, None
    
    def check_death_cross(
        self,
        df: pd.DataFrame,
        current_idx: int,
        lookback_hours: int = 24,
        n1: int = None,
        n2: int = None
    ) -> Tuple[bool, Optional[float]]:
        """Check if a death cross occurred (short SMA crosses below long SMA)"""
        if n1 is None:
            n1 = self.short_sma
        if n2 is None:
            n2 = self.long_sma
            
        if current_idx < max(n1, n2):
            return False, None
        
        if current_idx >= len(df):
            return False, None
        
        # Get SMA columns based on periods
        if n1 == self.short_sma_downtrend and n2 == self.long_sma:
            sma_short_col = 'sma_short_downtrend'
            sma_long_col = 'sma_long'
        elif n1 == self.short_sma_take_profit and n2 == self.long_sma_take_profit:
            sma_short_col = 'sma_short_take_profit'
            sma_long_col = 'sma_long_take_profit'
        else:
            sma_short_col = 'sma_short'
            sma_long_col = 'sma_long'
        
        start_idx = max(0, current_idx - lookback_hours)
        for i in range(start_idx, current_idx):
            if i == 0:
                continue
            
            prev_row = df.iloc[i - 1]
            curr_row = df.iloc[i]
            
            if pd.isna(prev_row.get(sma_short_col)) or pd.isna(prev_row.get(sma_long_col)):
                continue
            if pd.isna(curr_row.get(sma_short_col)) or pd.isna(curr_row.get(sma_long_col)):
                continue
            
            # Death cross: prev short >= prev long AND curr short < curr long
            if prev_row[sma_short_col] >= prev_row[sma_long_col] and curr_row[sma_short_col] < curr_row[sma_long_col]:
                return True, curr_row['close']
        
        return False, None
    
    def check_stop_loss(self, position: Position, current_price: float) -> bool:
        """Check if stop loss triggered"""
        if not self.use_stop_loss:
            return False
        pct_change = position.profit_loss_pct(current_price)
        return pct_change <= -self.stop_loss_pct
    
    def check_volatility_stop(self, position: Position, df: pd.DataFrame, idx: int) -> bool:
        if self.vol_lookback is None:
            return False
        vol = df['_prior_vol_pct'].iat[idx]
        if not math.isfinite(vol):
            return False
        threshold = min(self.vol_max_pct, max(self.vol_min_pct, self.vol_multiplier * vol))
        return position.profit_loss_pct(df['close'].iat[idx]) <= -threshold

    def check_trailing_stop(self, position: Position, current_price: float) -> bool:
        """Check if trailing stop triggered.
        
        Sells if price has dropped trailing_stop_pct below the high water mark.
        The high water mark tracks the highest price seen since buying.
        Only activates after position has gained at least trailing_stop_floor_pct
        above the buy price (the "floor").
        """
        if not self.use_trailing_stop:
            return False
        if position.high_water_mark <= 0:
            return False
        # Floor check: trailing stop only activates once position has reached the floor
        gain_from_buy = ((position.high_water_mark - position.avg_buy_price) / position.avg_buy_price) * 100 if position.avg_buy_price > 0 else 0
        if gain_from_buy < self.trailing_stop_floor_pct:
            return False
        drop_from_high = ((position.high_water_mark - current_price) / position.high_water_mark) * 100
        return drop_from_high >= self.trailing_stop_pct
    
    def check_take_profit(self, position: Position, current_price: float) -> bool:
        """Check if take profit triggered"""
        pct_change = position.profit_loss_pct(current_price)
        return pct_change >= self.take_profit_pct
    
    def check_sudden_drop(
        self,
        df: pd.DataFrame,
        current_idx: int,
        pct_threshold_1hr: float = 15.0,  # FIXED: main.py uses 15% in 1hr
        pct_threshold_2hr: float = 10.0   # FIXED: main.py uses 10% in 2hr
    ) -> bool:
        """
        Check for sudden price drops.
        
        Matches main.py sudden_drop():
        - 10% drop in 2 hours OR
        - 15% drop in 1 hour
        """
        if current_idx < 2 or current_idx >= len(df):
            return False
        
        current_price = df.iloc[current_idx]['close']
        
        # 1 hour ago - check for 15% drop
        if current_idx >= 1:
            price_1_ago = df.iloc[current_idx - 1]['close']
            pct_change_1 = ((current_price - price_1_ago) / price_1_ago) * 100
            if pct_change_1 <= -pct_threshold_1hr:
                return True
        
        # 2 hours ago - check for 10% drop
        if current_idx >= 2:
            price_2_ago = df.iloc[current_idx - 2]['close']
            pct_change_2 = ((current_price - price_2_ago) / price_2_ago) * 100
            if pct_change_2 <= -pct_threshold_2hr:
                return True
        
        return False
class IntradayBacktester:
    """
    Intraday backtesting engine for day trading simulation.
    
    ACCURATELY simulates main.py behavior:
    - Market trend filtering (uptrend required for buys)
    - Dynamic SMA adjustment
    - Profit before EOD selling
    - No buying after 1:30pm
    - Slope-based symbol ordering
    - Price cap filtering
    """
    
    def __init__(
        self,
        initial_capital: float = 10000.0,
        max_positions: int = 5,
        max_position_pct: float = 20.0,  # purchase_limit_percentage
        use_total_investment_cap: int = 2,  # 0=legacy flawed, 1=total cap, 2=per-stock pct
        strategy: Optional[IntradayTradingStrategy] = None,
        day_trade_limit: int = 3,  # Pattern day trader limit
        *,
        fee_bps: float = 0.0,
        slippage_bps: float = 0.0,
        net_profit_floor_pct: Optional[float] = None,
    ):
        if not (0 <= fee_bps and 0 <= slippage_bps and fee_bps + slippage_bps < 10000):
            raise ValueError('Costs must be nonnegative and sum to less than 10000 bps')
        self.cost_rate = (fee_bps + slippage_bps) / 10000
        if net_profit_floor_pct is not None and not 0 <= net_profit_floor_pct < math.inf:
            raise ValueError('Profit floor must be finite and nonnegative')
        self.net_profit_floor_pct = net_profit_floor_pct
        self.initial_capital = initial_capital
        self.max_positions = max_positions
        self.max_position_pct = max_position_pct
        self.use_total_investment_cap = use_total_investment_cap
        self.strategy = strategy or IntradayTradingStrategy()
        self.day_trade_limit = day_trade_limit
        
        # State
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.daily_stats: List[DailyStats] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        
        # NEW: Track daily state for dynamic SMA
        self.day_trades_today: int = 0
        self.took_profit_today: bool = False
        self.symbols_traded_today: set = set()
    
    def reset(self):
        """Reset backtester state"""
        self.cash = self.initial_capital
        self.positions = {}
        self.trades = []
        self.daily_stats = []
        self.equity_curve = []
        self.day_trades_today = 0
        self.took_profit_today = False
        self.symbols_traded_today = set()
    
    def reset_daily_state(self):
        """Reset state at start of each trading day"""
        self.day_trades_today = 0
        self.took_profit_today = False
        self.symbols_traded_today = set()
        
        # Reset position daily flags
        for pos in self.positions.values():
            pos.traded_today = False
            pos.took_profit_today = False
    
    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate total portfolio value"""
        positions_value = sum(
            pos.current_value(current_prices.get(symbol, pos.avg_buy_price)) * (1 - self.cost_rate)
            for symbol, pos in self.positions.items()
        )
        return self.cash + positions_value
    
    def calculate_position_size(self, price: float) -> int:
        """Calculate shares to buy based on position sizing.
        
        Three modes controlled by use_total_investment_cap:
          0 (legacy):  Per-stock cap using flawed formula (limit = equity / pct).
          1 (total):   max_position_pct caps TOTAL invested across all positions.
                       1-share exception when budget exceeded.
          2 (per-stock pct): Each position capped at equity * (pct / 100).
        """
        import math
        if not math.isfinite(price) or price <= 0:
            return 0
        price *= 1 + self.cost_rate
        equity = self.cash + sum(p.total_cost for p in self.positions.values())
        if not math.isfinite(equity) or equity <= 0:
            return 0
        currently_invested = sum(p.total_cost for p in self.positions.values())
        max_from_cash = self.cash * 0.95  # Keep 5% reserve
        
        if self.use_total_investment_cap == 1:
            # Mode 1: Total investment cap across all positions
            investment_limit = equity * (self.max_position_pct / 100)
            remaining_budget = investment_limit - currently_invested
            
            if remaining_budget <= 0:
                # Budget exhausted — allow exactly 1 share as exception
                if price <= max_from_cash:
                    return 1
                return 0
            
            spendable = min(remaining_budget, max_from_cash)
            result = spendable / price
            if not math.isfinite(result):
                return 0
            shares = int(result)
            
            # 1-share exception if budget too small for a full share
            if shares <= 0 and price <= max_from_cash:
                return 1
            
            return max(0, shares)
        elif self.use_total_investment_cap == 2:
            # Mode 2: Per-stock percentage cap (correct percentage math)
            max_position_value = equity * (self.max_position_pct / 100)
            position_value = min(max_position_value, max_from_cash)
            result = position_value / price
            if not math.isfinite(result):
                return 0
            shares = int(result)
            return max(0, shares)
        else:
            # Mode 0 (legacy): Per-stock cap using flawed formula
            limit = equity / self.max_position_pct
            max_from_budget = min(limit, max_from_cash)
            result = max_from_budget / price
            if not math.isfinite(result):
                return 0
            shares = int(result)
            return max(0, shares)
    
    def execute_buy(
        self,
        symbol: str,
        price: float,
        shares: int,
        timestamp: datetime,
        reason: str,
        market_condition: str = ""
    ) -> Optional[Trade]:
        """Execute a buy order"""
        if shares <= 0:
            return None
        
        execution_cost = price * shares * self.cost_rate
        total_cost = price * shares + execution_cost
        if total_cost > self.cash:
            return None
        
        self.cash -= total_cost
        
        self.positions[symbol] = Position(
            symbol=symbol,
            shares=shares,
            avg_buy_price=price,
            buy_timestamp=timestamp,
            traded_today=True
        )
        self.positions[symbol].total_cost = total_cost
        
        # Track day trade
        self.symbols_traded_today.add(symbol)
        self.day_trades_today += 1
        
        trade = Trade(
            symbol=symbol,
            trade_type=TradeType.BUY,
            price=price,
            shares=shares,
            timestamp=timestamp,
            reason=reason,
            market_condition=market_condition,
            execution_cost=execution_cost,
        )
        self.trades.append(trade)
        return trade
    
    def execute_sell(
        self,
        symbol: str,
        price: float,
        timestamp: datetime,
        reason: str,
        market_condition: str = ""
    ) -> Optional[Trade]:
        """Execute a sell order"""
        if symbol not in self.positions:
            return None
        
        position = self.positions[symbol]
        shares = position.shares
        total_value = price * shares
        
        execution_cost = total_value * self.cost_rate
        self.cash += total_value - execution_cost
        
        # Track if this was a take profit
        if reason == SellReason.TAKE_PROFIT.value:
            self.took_profit_today = True
        
        del self.positions[symbol]
        
        trade = Trade(
            symbol=symbol,
            trade_type=TradeType.SELL,
            price=price,
            shares=shares,
            timestamp=timestamp,
            reason=reason,
            market_condition=market_condition,
            execution_cost=execution_cost,
        )
        self.trades.append(trade)
        return trade
    
    def run(
        self,
        symbols: List[str],
        days: int = 30,
        start_date: datetime = None,
        seed: int = None,
        verbose: bool = True,
        use_real_data: bool = False,
        real_data_cache: Dict[str, pd.DataFrame] = None,
        real_market_cache: pd.DataFrame = None,
        *,
        trade_from: Optional[date] = None,
    ) -> Dict:
        """
        Run intraday backtest with generated or real data.
        
        ACCURATELY simulates main.py behavior including:
        - Market trend filtering
        - Dynamic SMA adjustment
        - Profit before EOD selling
        - No buying after 1:30pm
        - Slope-based ordering
        
        Args:
            symbols: List of stock symbols
            days: Number of trading days to simulate
            start_date: Starting date (defaults to today - days)
            seed: Random seed for reproducibility
            verbose: Print trade details
            use_real_data: If True, download real data from Yahoo Finance via yfinance
            real_data_cache: Pre-downloaded symbol data dict (avoids re-downloading per gene)
            real_market_cache: Pre-downloaded market data DataFrame
            trade_from: Explicit first trading date; earlier bars only warm indicators.
        
        Returns:
            Dictionary with backtest results
        """
        self.reset()
        
        if start_date is None:
            start_date = datetime.now() - timedelta(days=days + 50)  # Extra days for SMA warmup
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"INTRADAY BACKTESTING - ACCURATE MAIN.PY SIMULATION")
            print(f"{'='*70}")
            print(f"Symbols: {', '.join(symbols)}")
            print(f"Trading Days: {days}")
            print(f"Initial Capital: ${self.initial_capital:,.2f}")
            print(f"Strategy: Hourly SMA({self.strategy.short_sma}/{self.strategy.long_sma})")
            print(f"Take Profit: {self.strategy.take_profit_pct}%")
            print(f"Stop Loss: {self.strategy.stop_loss_pct}%")
            print(f"\n⚙️  MAIN.PY MATCHING FEATURES:")
            print(f"   Market Filter: {'ON' if self.strategy.use_market_filter else 'OFF'}")
            print(f"   EOD Filter (no buy after 1:30pm): {'ON' if self.strategy.use_eod_filter else 'OFF'}")
            print(f"   Profit Before EOD Sell: {'ON' if self.strategy.use_profit_before_eod else 'OFF'}")
            print(f"   Price > 5hr Ago Check: {'ON' if self.strategy.use_price_5hr_check else 'OFF'}")
            print(f"   Price > Cross Price Check: {'ON' if self.strategy.use_price_cross_check else 'OFF'}")
            print(f"   Dynamic SMA: {'ON' if self.strategy.use_dynamic_sma else 'OFF'}")
            print(f"   Slope Ordering: {'ON' if self.strategy.use_slope_ordering else 'OFF'}")
            print(f"   Price Cap (${self.strategy.price_cap_value}): {'ON' if self.strategy.use_price_cap else 'OFF'}")
        data_source = "REAL (yfinance)" if use_real_data else "SYNTHETIC"
        
        if verbose:
            print(f"   Data Source: {data_source}")
            print(f"{'='*70}\n")
        
        # ---- Data acquisition: real or synthetic ----
        if use_real_data:
            # Use pre-downloaded caches if provided (optimizer passes these in)
            if real_market_cache is not None:
                market_data = real_market_cache
            else:
                if verbose:
                    print("Downloading real market index data (SPY/DIA/QQQ)...")
                market_data = download_real_market_data(
                    days=days,
                    uptrend_threshold_pct=self.strategy.uptrend_threshold_pct,
                    major_downtrend_threshold_pct=self.strategy.major_downtrend_threshold_pct,
                    use_momentum_check=self.strategy.use_momentum_check
                )
            
            symbol_data: Dict[str, pd.DataFrame] = {}
            # Lazy parquet cache (cloud Ray): DON'T pre-materialize the whole
            # universe into symbol_data — assign the proxy directly. The sim
            # loop already pulls each symbol on demand via .get(), which the
            # proxy streams from SSD into a bounded LRU. This keeps a worker's
            # RAM at the LRU working set instead of ~576 symbols.
            if real_data_cache is not None and getattr(real_data_cache, '_is_lazy_cache', False):
                symbol_data = real_data_cache
            else:
                for i, symbol in enumerate(symbols):
                    try:
                        if real_data_cache is not None and symbol in real_data_cache:
                            df = real_data_cache[symbol].copy()
                        elif real_data_cache is not None:
                            # Cache provided but symbol missing (e.g. filtered out in CV fold) — skip
                            continue
                        else:
                            if verbose:
                                print(f"Downloading real data for {symbol}...")
                            df = download_real_data(symbol, days)
                        df = self.strategy.calculate_indicators(df)
                        symbol_data[symbol] = df
                    except (ValueError, TypeError, KeyError):
                        # Skip symbols that fail download (e.g. Yahoo throttling)
                        continue
        else:
            # Synthetic data (original behavior)
            market_data = generate_market_data(
                start_date, days + 60, seed,
                uptrend_threshold_pct=self.strategy.uptrend_threshold_pct,
                major_downtrend_threshold_pct=self.strategy.major_downtrend_threshold_pct,
                use_momentum_check=self.strategy.use_momentum_check
            )
            
            symbol_data: Dict[str, pd.DataFrame] = {}
            for i, symbol in enumerate(symbols):
                if verbose:
                    print(f"Generating intraday data for {symbol}...")
                
                sym_seed = seed + i if seed else None
                df = generate_golden_cross_intraday(
                    symbol,
                    start_date,
                    days + 50,  # Extra for SMA warmup
                    initial_price=100 + i * 50,  # Different starting prices
                    seed=sym_seed
                )
                df = self.strategy.calculate_indicators(df)
                symbol_data[symbol] = df
        
        # Get unique timestamps across all data
        all_timestamps = set()
        for df in symbol_data.values():
            all_timestamps.update(df['datetime'].tolist())
        all_timestamps = sorted(all_timestamps)
        
        # Skip warmup period
        warmup_hours = self.strategy.long_sma + 10
        if trade_from is not None:
            all_timestamps = [ts for ts in all_timestamps if ts.date() >= trade_from]
        elif len(all_timestamps) > warmup_hours:
            all_timestamps = all_timestamps[warmup_hours:]
        if not all_timestamps:
            raise ValueError('No bars in the trading window')
        
        # Optimization 1: Build per-symbol datetime→index dicts for O(1) lookups
        symbol_ts_idx = {}
        for symbol, df in symbol_data.items():
            symbol_ts_idx[symbol] = dict(zip(df['datetime'], df.index))
        
        # Optimization 2: Convert market_data DataFrame to dict keyed by date
        market_dict = {}
        for _, row in market_data.iterrows():
            market_dict[row['date']] = {
                'is_uptrend': row['is_uptrend'],
                'is_major_downtrend': row['is_major_downtrend'],
                'market_condition': row['market_condition'],
            }
        
        if verbose:
            trading_days = len(set(ts.date() for ts in all_timestamps))
            print(f"\nSimulating {len(all_timestamps)} hourly bars ({trading_days} trading days)...\n")
        
        current_date = None
        daily_trades = 0
        daily_pnl = 0.0
        
        # Stats tracking
        rejected_buys = {
            'market_downtrend': 0,
            'major_downtrend': 0,
            'eod_filter': 0,
            'price_5hr': 0,
            'slope_filter': 0,
            'price_cap': 0,
            'day_trade_limit': 0,
            'five_year_check': 0
        }
        
        last_prices = {}
        # Main simulation loop
        for timestamp in all_timestamps:
            # Track daily stats and reset daily state
            if current_date != timestamp.date():
                if current_date is not None and verbose:
                    portfolio_value = self.get_portfolio_value({
                        sym: symbol_data[sym].iloc[symbol_ts_idx[sym][timestamp]]['close']
                        if timestamp in symbol_ts_idx[sym] else 100
                        for sym in symbol_data
                    })
                    
                    # Get market condition for logging
                    mkt = market_dict.get(current_date)
                    market_status = mkt['market_condition'] if mkt else 'unknown'
                    
                    if daily_trades > 0:
                        print(f"  📊 Day {current_date} [{market_status}]: {daily_trades} trades, P/L: ${daily_pnl:+.2f}, Portfolio: ${portfolio_value:,.2f}")
                
                current_date = timestamp.date()
                daily_trades = 0
                daily_pnl = 0.0
                self.reset_daily_state()
            
            # Get market condition for this day (O(1) dict lookup)
            mkt = market_dict.get(current_date)
            if mkt is None:
                market_uptrend = True
                market_major_downtrend = False
                market_condition = MarketCondition.NEUTRAL.value
            else:
                market_uptrend = mkt['is_uptrend']
                market_major_downtrend = mkt['is_major_downtrend']
                market_condition = mkt['market_condition']
            
            # Get dynamic SMA periods based on market condition
            n1, n2 = self.strategy.get_dynamic_sma_periods(
                market_in_downtrend=not market_uptrend,
                took_profit_today=self.took_profit_today,
                traded_today=len(self.symbols_traded_today) > 0
            )
            
            current_prices = {}
            for symbol, df in symbol_data.items():
                idx = symbol_ts_idx[symbol].get(timestamp)
                if idx is not None:
                    current_prices[symbol] = df.iloc[idx]['close']
            
            last_prices.update(current_prices)
            
            # Check positions for sell signals
            positions_to_check = list(self.positions.keys())
            for symbol in positions_to_check:
                if symbol not in current_prices:
                    continue
                
                price = current_prices[symbol]
                position = self.positions[symbol]
                df = symbol_data.get(symbol)
                
                if df is None:
                    continue
                
                current_idx = symbol_ts_idx[symbol].get(timestamp)
                if current_idx is None:
                    continue
                
                # Update high water mark for trailing stop
                if price > position.high_water_mark:
                    position.high_water_mark = price
                
                # Check ALL sell conditions independently (matches main.py)
                # main.py checks every condition and joins reasons with comma
                sell_reasons_list = []
                floor = self.net_profit_floor_pct
                net_proceeds = position.current_value(price) * (1 - self.cost_rate)
                allow_profit_exit = floor is None or net_proceeds >= position.total_cost * (1 + floor / 100)
                
                # 1. Death cross (with dynamic SMA)
                if self.strategy.check_death_cross(df, current_idx, n1=n1, n2=n2)[0]:
                    sell_reasons_list.append(SellReason.DEATH_CROSS.value)
                
                # 2. Sudden drop (10% in 2hr OR 15% in 1hr)
                if self.strategy.check_sudden_drop(df, current_idx):
                    sell_reasons_list.append(SellReason.SUDDEN_DROP.value)
                
                # 3. Take profit
                if allow_profit_exit and self.strategy.check_take_profit(position, price):
                    sell_reasons_list.append(SellReason.TAKE_PROFIT.value)
                
                # 4. Profit before EOD
                if allow_profit_exit and self.strategy.check_profit_before_eod(position, price, timestamp):
                    sell_reasons_list.append(SellReason.PROFIT_BEFORE_EOD.value)
                
                # 5. Stop loss
                if self.strategy.check_stop_loss(position, price):
                    sell_reasons_list.append(SellReason.STOP_LOSS.value)
                if self.strategy.check_volatility_stop(position, df, current_idx):
                    sell_reasons_list.append(SellReason.VOLATILITY_STOP.value)
                
                # 6. Trailing stop
                if allow_profit_exit and self.strategy.check_trailing_stop(position, price):
                    sell_reasons_list.append(SellReason.TRAILING_STOP.value)
                
                # 7. End of day close (optional, backtester-specific)
                if self.strategy.close_at_eod and timestamp.hour == 15:
                    sell_reasons_list.append(SellReason.END_OF_DAY.value)
                
                sell_reason = ",".join(sell_reasons_list) if sell_reasons_list else None
                
                if sell_reason:
                    trade = self.execute_sell(symbol, price, timestamp, sell_reason, market_condition)
                    if trade:
                        pnl = trade.total_value - trade.execution_cost - position.total_cost
                        pnl_pct = pnl / position.total_cost * 100
                        daily_trades += 1
                        daily_pnl += pnl
                        
                        if verbose:
                            emoji = "✅" if pnl > 0 else "❌"
                            print(f"  {emoji} SELL {symbol}: {position.shares:.0f}sh @ ${price:.2f} "
                                  f"[{sell_reason}] P/L: ${pnl:+.2f} ({pnl_pct:+.2f}%)")
            
            # Check for buy signals (only if we have capacity)
            if len(self.positions) < self.max_positions:
                # Calculate slopes for all symbols (matches order_symbols_by_slope)
                symbol_slopes = []
                for symbol in symbols:
                    if symbol in self.positions:
                        continue
                    
                    df = symbol_data.get(symbol)
                    if df is None:
                        continue
                    
                    current_idx = symbol_ts_idx[symbol].get(timestamp)
                    if current_idx is None:
                        continue
                    
                    slope = self.strategy.calculate_slope(df, current_idx)
                    symbol_slopes.append((symbol, slope, current_idx))
                
                # Sort by slope descending (matches main.py)
                if self.strategy.use_slope_ordering:
                    symbol_slopes.sort(key=lambda x: x[1], reverse=True)
                
                for symbol, slope, current_idx in symbol_slopes:
                    if len(self.positions) >= self.max_positions:
                        break
                    if symbol in self.positions:
                        continue
                    
                    if symbol not in current_prices:
                        continue
                    
                    df = symbol_data.get(symbol)
                    if df is None:
                        continue
                    
                    price = current_prices[symbol]
                    
                    # NEW: Check all buy conditions matching main.py
                    
                    # 1. Price cap filter
                    if self.strategy.use_price_cap and price > self.strategy.price_cap_value:
                        rejected_buys['price_cap'] += 1
                        continue
                    
                    # 2. Slope filter (matches order_symbols_by_slope threshold)
                    if self.strategy.use_slope_ordering and slope <= self.strategy.slope_threshold:
                        rejected_buys['slope_filter'] += 1
                        continue
                    
                    # 3. Market uptrend required
                    if self.strategy.use_market_filter and not market_uptrend:
                        rejected_buys['market_downtrend'] += 1
                        continue
                    
                    # 4. No buying in major downtrend
                    if self.strategy.use_market_filter and market_major_downtrend:
                        rejected_buys['major_downtrend'] += 1
                        continue
                    
                    # 5. No buying after 1:30pm (EOD filter)
                    if self.strategy.use_eod_filter and self.strategy.is_eod(timestamp):
                        rejected_buys['eod_filter'] += 1
                        continue
                    
                    # 6. Day trade limit check
                    if self.day_trades_today >= self.day_trade_limit:
                        rejected_buys['day_trade_limit'] += 1
                        continue
                    
                    # 7. Five year check (matches main.py five_year_check)
                    # Rejects stocks that haven't risen over available history
                    if not self.strategy.check_five_year(df, current_idx):
                        rejected_buys['five_year_check'] += 1
                        continue
                    
                    # 8. Check golden cross using same SMA as sell (short_sma/long_sma from config)
                    is_golden_cross, cross_price, price_5hr_ago = self.strategy.check_golden_cross(
                        df, current_idx
                    )
                    
                    if not is_golden_cross:
                        continue
                    
                    # 9. Price must be > 5 hours ago (matches main.py cross[2] > cross[3])
                    if self.strategy.use_price_5hr_check:
                        if price_5hr_ago is not None and price <= price_5hr_ago:
                            rejected_buys['price_5hr'] += 1
                            continue
                    
                    # All conditions passed - execute buy
                    shares = self.calculate_position_size(price)
                    if shares > 0:
                        trade = self.execute_buy(symbol, price, shares, timestamp, "golden_cross", market_condition)
                        if trade:
                            daily_trades += 1
                            if verbose:
                                print(f"  🟢 BUY  {symbol}: {shares}sh @ ${price:.2f} "
                                      f"[golden_cross, slope={slope:.4f}] Cost: ${price * shares:.2f}")
            self.equity_curve.append((timestamp, self.get_portfolio_value(last_prices)))

        # Close remaining positions at end of backtest
        if self.positions and verbose:
            print(f"\nClosing {len(self.positions)} remaining positions at end of backtest...")
        
        for symbol in list(self.positions.keys()):
            if symbol in last_prices:
                price = last_prices[symbol]
                position = self.positions[symbol]
                trade = self.execute_sell(symbol, price, all_timestamps[-1], SellReason.END_OF_BACKTEST.value)
                if trade and verbose:
                    pnl = trade.total_value - trade.execution_cost - position.total_cost
                    pnl_pct = pnl / position.total_cost * 100
                    print(f"  📤 CLOSE {symbol}: {position.shares:.0f}sh @ ${price:.2f} P/L: ${pnl:+.2f} ({pnl_pct:+.2f}%)")
        
        # Calculate final results
        results = self._calculate_results(symbols, all_timestamps[0], all_timestamps[-1])
        
        # Add rejected buy stats
        results['rejected_buys'] = rejected_buys
        results['features'] = {
            'market_filter': self.strategy.use_market_filter,
            'eod_filter': self.strategy.use_eod_filter,
            'profit_before_eod': self.strategy.use_profit_before_eod,
            'price_5hr_check': self.strategy.use_price_5hr_check,
            'price_cross_check': self.strategy.use_price_cross_check,
            'dynamic_sma': self.strategy.use_dynamic_sma,
            'slope_ordering': self.strategy.use_slope_ordering,
            'price_cap': self.strategy.use_price_cap
        }
        
        if verbose:
            self._print_results(results)
        
        return results
    
    def _calculate_results(
        self,
        symbols: List[str],
        start_date: datetime,
        end_date: datetime
    ) -> Dict:
        """Calculate backtest metrics"""
        total_trades = len(self.trades)
        buy_trades = [t for t in self.trades if t.trade_type == TradeType.BUY]
        sell_trades = [t for t in self.trades if t.trade_type == TradeType.SELL]
        
        # Enhancement #10: Track exit reasons distribution
        exit_reasons = {}
        for trade in sell_trades:
            reason = trade.reason
            if reason not in exit_reasons:
                exit_reasons[reason] = {'count': 0, 'total_pnl': 0.0, 'wins': 0, 'losses': 0}
            exit_reasons[reason]['count'] += 1
        
        # Match buys with sells to calculate P&L
        winning_trades = 0
        losing_trades = 0
        total_wins = 0.0
        total_losses = 0.0
        
        buy_costs = {}
        for trade in self.trades:
            if trade.trade_type == TradeType.BUY:
                buy_costs[trade.symbol] = trade.total_value + trade.execution_cost
            elif trade.trade_type == TradeType.SELL:
                if trade.symbol in buy_costs:
                    pnl = trade.total_value - trade.execution_cost - buy_costs.pop(trade.symbol)
                    
                    # Track P&L per exit reason
                    if trade.reason in exit_reasons:
                        exit_reasons[trade.reason]['total_pnl'] += pnl
                        if pnl > 0:
                            exit_reasons[trade.reason]['wins'] += 1
                        else:
                            exit_reasons[trade.reason]['losses'] += 1
                    
                    if pnl > 0:
                        winning_trades += 1
                        total_wins += pnl
                    else:
                        losing_trades += 1
                        total_losses += abs(pnl)

        
        final_capital = self.cash
        total_return = final_capital - self.initial_capital
        total_return_pct = (total_return / self.initial_capital) * 100
        
        # Calculate max drawdown from equity curve
        max_drawdown = 0.0
        max_drawdown_pct = 0.0
        peak = self.initial_capital
        
        for _, equity in self.equity_curve:
            if equity > peak:
                peak = equity
            drawdown = peak - equity
            if drawdown > max_drawdown:
                max_drawdown = drawdown
            if peak > 0:
                max_drawdown_pct = max(max_drawdown_pct, drawdown / peak * 100)
        
        # Calculate Sharpe ratio (simplified)
        if len(self.equity_curve) > 1:
            returns = []
            for i in range(1, len(self.equity_curve)):
                prev_eq = self.equity_curve[i-1][1]
                curr_eq = self.equity_curve[i][1]
                if prev_eq > 0:
                    returns.append((curr_eq - prev_eq) / prev_eq)
            
            if returns and np.std(returns) > 0:
                # Annualize: assume 7 hours/day, 252 days/year = 1764 hours
                sr = (np.mean(returns) / np.std(returns)) * np.sqrt(1764)
                sharpe_ratio = sr if math.isfinite(sr) else 0.0
            else:
                sharpe_ratio = 0.0
        else:
            sharpe_ratio = 0.0
        
        win_rate = (winning_trades / (winning_trades + losing_trades) * 100) if (winning_trades + losing_trades) > 0 else 0
        avg_win = total_wins / winning_trades if winning_trades > 0 else 0
        avg_loss = total_losses / losing_trades if losing_trades > 0 else 0
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        
        # Calculate trades per day
        trading_days = len(set(ts.date() for ts, _ in self.equity_curve))
        trades_per_day = len(sell_trades) / trading_days if trading_days > 0 else 0
        
        return {
            'start_date': str(start_date),
            'end_date': str(end_date),
            'initial_capital': self.initial_capital,
            'final_capital': round(final_capital, 2),
            'total_return': round(total_return, 2),
            'total_return_pct': round(total_return_pct, 2),
            'total_trades': total_trades,
            'buy_trades': len(buy_trades),
            'sell_trades': len(sell_trades),
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': round(win_rate, 2),
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'profit_factor': round(profit_factor, 2) if profit_factor != float('inf') else 'inf',
            'max_drawdown': round(max_drawdown, 2),
            'max_drawdown_pct': round(max_drawdown_pct, 2),
            'sharpe_ratio': round(sharpe_ratio, 4),
            'trading_days': trading_days,
            'trades_per_day': round(trades_per_day, 2),
            'symbols_tested': symbols,
            'exit_reasons': exit_reasons,  # Enhancement #10: Exit reason tracking
            'strategy': {
                'short_sma': self.strategy.short_sma,
                'long_sma': self.strategy.long_sma,
                'golden_cross_buy_days': self.strategy.golden_cross_buy_days,
                'stop_loss_pct': self.strategy.stop_loss_pct,
                'take_profit_pct': self.strategy.take_profit_pct
            }
        }
    
    def _print_results(self, results: Dict):
        """Print formatted results"""
        print(f"\n{'='*70}")
        print(f"BACKTEST RESULTS (ACCURATE MAIN.PY SIMULATION)")
        print(f"{'='*70}")
        
        print(f"\n📅 Period: {results['start_date'][:10]} to {results['end_date'][:10]}")
        print(f"📈 Symbols: {', '.join(results['symbols_tested'])}")
        
        print(f"\n💰 FINANCIAL SUMMARY")
        print(f"   Initial Capital:  $ {results['initial_capital']:>12,.2f}")
        print(f"   Final Capital:    $ {results['final_capital']:>12,.2f}")
        print(f"   Total Return:     $ {results['total_return']:>+12,.2f} ({results['total_return_pct']:+.2f}%)")
        
        print(f"\n📊 PERFORMANCE METRICS")
        print(f"   Max Drawdown:     $ {results['max_drawdown']:>12,.2f} ({results['max_drawdown_pct']:.2f}%)")
        print(f"   Sharpe Ratio:       {results['sharpe_ratio']:>12.4f}")
        
        print(f"\n🎯 TRADING STATISTICS")
        print(f"   Trading Days:       {results['trading_days']:>12}")
        print(f"   Total Trades:       {results['total_trades']:>12}")
        print(f"   Trades/Day:         {results['trades_per_day']:>12.2f}")
        print(f"   Winning Trades:     {results['winning_trades']:>12}")
        print(f"   Losing Trades:      {results['losing_trades']:>12}")
        print(f"   Win Rate:           {results['win_rate']:>11.2f}%")
        print(f"   Avg Win:          $ {results['avg_win']:>12,.2f}")
        print(f"   Avg Loss:         $ {results['avg_loss']:>12,.2f}")
        pf = results['profit_factor']
        pf_str = f"{pf:>12.2f}" if pf != 'inf' else "         inf"
        print(f"   Profit Factor:      {pf_str}")
        
        # Enhancement #10: Show exit reason breakdown
        if 'exit_reasons' in results and results['exit_reasons']:
            print(f"\n📤 EXIT REASON BREAKDOWN")
            exit_reasons = results['exit_reasons']
            total_exits = sum(r['count'] for r in exit_reasons.values())
            for reason, stats in sorted(exit_reasons.items(), key=lambda x: -x[1]['count']):
                pct = (stats['count'] / total_exits * 100) if total_exits > 0 else 0
                win_rate = (stats['wins'] / stats['count'] * 100) if stats['count'] > 0 else 0
                avg_pnl = stats['total_pnl'] / stats['count'] if stats['count'] > 0 else 0
                print(f"   {reason:20}: {stats['count']:>4} ({pct:5.1f}%) | Win: {win_rate:5.1f}% | Avg P/L: ${avg_pnl:>+8.2f}")
        
        # NEW: Show rejected buy reasons
        if 'rejected_buys' in results:
            print(f"\n🚫 REJECTED BUY SIGNALS (main.py filters)")
            rejected = results['rejected_buys']
            total_rejected = sum(rejected.values())
            print(f"   Total Rejected:     {total_rejected:>12}")
            if rejected.get('market_downtrend', 0) > 0:
                print(f"   Market Downtrend:   {rejected['market_downtrend']:>12}")
            if rejected.get('major_downtrend', 0) > 0:
                print(f"   Major Downtrend:    {rejected['major_downtrend']:>12}")
            if rejected.get('eod_filter', 0) > 0:
                print(f"   After 1:30pm EOD:   {rejected['eod_filter']:>12}")
            if rejected.get('price_5hr', 0) > 0:
                print(f"   Price < 5hr Ago:    {rejected['price_5hr']:>12}")
            if rejected.get('slope_filter', 0) > 0:
                print(f"   Low Slope:          {rejected['slope_filter']:>12}")
            if rejected.get('price_cap', 0) > 0:
                print(f"   Over Price Cap:     {rejected['price_cap']:>12}")
            if rejected.get('day_trade_limit', 0) > 0:
                print(f"   Day Trade Limit:    {rejected['day_trade_limit']:>12}")
        
        print(f"\n⚙️  STRATEGY CONFIGURATION")
        strat = results['strategy']
        print(f"   Hourly SMA: {strat['short_sma']}/{strat['long_sma']}")
        print(f"   Golden Cross Lookback: {strat['golden_cross_buy_days']} trading days")
        print(f"   Stop Loss: {strat['stop_loss_pct']}%")
        print(f"   Take Profit: {strat['take_profit_pct']}%")
        
        # NEW: Show enabled features
        if 'features' in results:
            print(f"\n🔧 MAIN.PY MATCHING FEATURES")
            features = results['features']
            for feature, enabled in features.items():
                status = "✅ ON" if enabled else "❌ OFF"
                print(f"   {feature}: {status}")
        
        print(f"\n{'='*70}")


def main():
    # Legacy CLI defaults only; importing the offline engine never imports config.
    try:
        from config import price_cap, purchase_limit_mode, stop_loss_percent, take_profit_percent
    except ImportError:
        price_cap, purchase_limit_mode, stop_loss_percent, take_profit_percent = 2100, 2, 5, 0.70
    start_time = datetime.now()
    print(f"\n⏱️  Backtest started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    parser = argparse.ArgumentParser(
        description='Intraday Backtesting for RobinhoodBot Day Trading (Accurate main.py Simulation)'
    )
    parser.add_argument(
        '--symbols', type=str, default='AAPL,MSFT,GOOGL',
        help='Comma-separated list of symbols (default: AAPL,MSFT,GOOGL)'
    )
    parser.add_argument(
        '--days', type=int, default=30,
        help='Number of trading days to simulate (default: 30)'
    )
    parser.add_argument(
        '--capital', type=float, default=10000,
        help='Initial capital (default: 10000)'
    )
    parser.add_argument(
        '--short-sma', type=int, default=20,
        help='Short SMA period in hours (default: 20)'
    )
    parser.add_argument(
        '--long-sma', type=int, default=50,
        help='Long SMA period in hours (default: 50)'
    )
    parser.add_argument(
        '--take-profit', type=float, default=take_profit_percent,
        help=f'Take profit percentage (default: {take_profit_percent})'
    )
    parser.add_argument(
        '--stop-loss', type=float, default=stop_loss_percent,
        help=f'Stop loss percentage (default: {stop_loss_percent})'
    )
    parser.add_argument(
        '--golden-cross-buy-days', type=int, default=2,
        help='Trading days to look back for golden cross (default: 2)'
    )
    parser.add_argument(
        '--max-positions', type=int, default=5,
        help='Maximum number of concurrent positions (default: 5)'
    )
    parser.add_argument(
        '--close-eod', action='store_true',
        help='Close all positions at end of each day'
    )
    parser.add_argument(
        '--seed', type=int, default=None,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress trade-by-trade output'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output file for results (JSON)'
    )
    
    # NEW: Main.py matching feature toggles
    parser.add_argument(
        '--no-market-filter', action='store_true',
        help='Disable market trend filtering (not recommended - less accurate)'
    )
    parser.add_argument(
        '--no-eod-filter', action='store_true',
        help='Disable no-buy-after-1:30pm filter (not recommended - less accurate)'
    )
    parser.add_argument(
        '--no-profit-before-eod', action='store_true',
        help='Disable profit_before_eod sell trigger (not recommended - less accurate)'
    )
    parser.add_argument(
        '--no-price-5hr-check', action='store_true',
        help='Disable price > 5hr ago check (not recommended - less accurate)'
    )
    parser.add_argument(
        '--no-dynamic-sma', action='store_true',
        help='Disable dynamic SMA adjustment (not recommended - less accurate)'
    )
    parser.add_argument(
        '--no-slope-ordering', action='store_true',
        help='Disable slope-based symbol ordering (not recommended - less accurate)'
    )
    parser.add_argument(
        '--no-price-cap', action='store_true',
        help='Disable price cap filter'
    )
    parser.add_argument(
        '--price-cap', type=float, default=price_cap,
        help=f'Maximum stock price to consider (default: {price_cap})'
    )
    parser.add_argument(
        '--simple-mode', action='store_true',
        help='Disable ALL main.py filters (runs like old simplified backtest)'
    )
    parser.add_argument(
        '--real-data', action='store_true',
        help='Use real Yahoo Finance data (via yfinance) instead of synthetic data. '
             'Downloads hourly OHLCV for each symbol and SPY/DIA/QQQ for market conditions. '
             'Requires: pip install yfinance'
    )
    
    args = parser.parse_args()
    
    symbols = [s.strip().upper() for s in args.symbols.split(',')]
    
    # Determine feature toggles
    if args.simple_mode:
        use_market_filter = False
        use_eod_filter = False
        use_profit_before_eod = False
        use_price_5hr_check = False
        use_price_cross_check = False
        use_dynamic_sma = False
        use_slope_ordering = False
        use_price_cap_filter = False
    else:
        use_market_filter = not args.no_market_filter
        use_eod_filter = not args.no_eod_filter
        use_profit_before_eod = not args.no_profit_before_eod
        use_price_5hr_check = not args.no_price_5hr_check
        use_price_cross_check = True  # Always on unless simple_mode
        use_dynamic_sma = not args.no_dynamic_sma
        use_slope_ordering = not args.no_slope_ordering
        use_price_cap_filter = not args.no_price_cap
    
    strategy = IntradayTradingStrategy(
        short_sma=args.short_sma,
        long_sma=args.long_sma,
        golden_cross_buy_days=args.golden_cross_buy_days,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        use_stop_loss=True,
        close_at_eod=args.close_eod,
        # Main.py matching features
        use_market_filter=use_market_filter,
        use_eod_filter=use_eod_filter,
        use_profit_before_eod=use_profit_before_eod,
        use_price_5hr_check=use_price_5hr_check,
        use_price_cross_check=use_price_cross_check,
        use_dynamic_sma=use_dynamic_sma,
        use_slope_ordering=use_slope_ordering,
        use_price_cap=use_price_cap_filter,
        price_cap_value=args.price_cap
    )
    
    backtester = IntradayBacktester(
        initial_capital=args.capital,
        max_positions=args.max_positions,
        use_total_investment_cap=purchase_limit_mode,
        strategy=strategy
    )
    
    # Check yfinance availability if --real-data requested
    if args.real_data and not YFINANCE_AVAILABLE:
        print("❌ --real-data requires yfinance. Install with: pip install yfinance")
        sys.exit(1)
    
    results = backtester.run(
        symbols=symbols,
        days=args.days,
        seed=args.seed,
        verbose=not args.quiet,
        use_real_data=args.real_data
    )
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")
    
    end_time = datetime.now()
    elapsed = end_time - start_time
    print(f"\n⏱️  Backtest completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⏱️  Total runtime: {elapsed.total_seconds():.2f} seconds")
    
    return results


if __name__ == '__main__':
    main()
