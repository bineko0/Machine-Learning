"""Turn prices into features: numbers known at close of bar t"""

import numpy as np
import pandas as pd

from strategies import RSIStrategy


#1: Past returns and volatility
def log_return(close, bars):
    """Log return over last 'bars' bars"""
    return np.log(close/close.shift(bars))


def volatility(close, window = 672):
    """Std of 15m log returns of last 7 days"""
    return log_return(close, 1).rolling(window).std()


#2: Indicators that need only the close
def sma_ratio(close, fast=20, slow=50):
    """Trend direction: how far the fast average is above the slow one"""
    return close.rolling(fast).mean() / close.rolling(slow).mean() - 1 


def rsi(prices, period=14):
    """Overbought or oversold, 0 to 100, from Phase 1"""
    return RSIStrategy(period=period).compute_rsi(prices)


def bollinger_width(close, window=20, k=2):
    """Squeeze or expansion" (upper-lower)/middle"""
    middle = close.rolling(window).mean()           # middle = SMA20
    std = close.rolling(window).std(ddof=0)         # ddof = divide by n, not n-1
    upper, lower = middle + k*std, middle - k*std
    return (upper - lower) / middle


def ulcer_index(close, window=14):
    """Depth of recent falls from rolling high, in %"""
    peak = close.rolling(window).max()              # max(last 14)
    fall = 100 * (close/peak - 1)
    return np.sqrt((fall**2).rolling(window).mean())


#3: Helper for later features
def wilder(series, period):
    """Wilder's average: each new bar has weight 1/period ~ SMMA"""
    return series.ewm(alpha=1/period, adjust=False, min_periods=period).mean()


def ema(series, span):
    """Exponential average: each new bar weight 2/(span + 1)"""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def atr(prices, period=14):
    """Average size of one bar, in USDT. Only a helper, not a feature"""
    prev_close=prices["Close"].shift(1)
    true_range=pd.concat([
        prices["High"] - prices["Low"],
        (prices["High"] - prev_close).abs(),
        (prices["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return wilder(true_range, period)


#4: Indicators that need high, low or volume
def adx(prices, period=14):
    """Trend strength, 0 to 100, no direction"""
    up = prices["High"].diff()
    down = -prices["Low"].diff()
    plus_dm = up.where((up>down) & (up>0),0)
    minus_dm = down.where((down>up) & (down > 0), 0)

    average_range = atr(prices, period)
    plus_di = 100 * wilder(plus_dm, period) / average_range
    minus_di = 100 * wilder(minus_dm, period) / average_range
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return wilder(dx, period)


def macd_hist(prices, fast=12, slow=26, signal=9, period=14):
    """Change in momentum: (MACD - its signal) / ATR"""
    close = prices["Close"]
    macd = ema(close, fast) - ema(close, slow)
    return (macd - ema(macd, signal)) / atr(prices, period)


def mfi(prices, window=14):
    """Volume behind the move, 0 to 100"""
    typical = (prices["High"] + prices["Low"] + prices["Close"]) / 3
    flow = typical * prices["volume"]
    change = typical.diff()
    up = flow.where(change > 0, 0).rolling(window).sum()
    down = flow.where(change < 0, 0).rolling(window).sum()
    total = up + down
    return (100 * up / total).mask(total == 0, 50)    


def cmf(prices, window=20):
    """Buying or selling pressure, -1 to 1"""
    high, low, close, volume = prices["High"], prices["Low"], prices["Close"], prices["volume"]
    place = ((close - low) - (high - close)) / (high - low)
    place = place.mask(high == low, 0)
    total = volume.rolling(window).sum()
    return ((place * volume).rolling(window).sum() / total).mask(total == 0, 0)


def obv_change(prices, window=96):
    """Volume trend of the last day, -1 to 1"""
    volume = prices["volume"]
    signed = np.sign(prices["Close"].diff()) * volume
    return signed.rolling(window).sum() / volume.rolling(window).sum()


#5: All features in one table
def make_features(prices):
    """One row per bar, one column per feature"""
    close = prices["Close"]
    return pd.DataFrame({
        "ret_1": log_return(close, 1),          # 15 minutes
        "ret_96": log_return(close, 96),        # 1 days
        "ret_2880": log_return(close, 2880),    # 30 days
        "vol_672": volatility(close),            # 7 days
        "sma_ratio": sma_ratio(close),
        "rsi": rsi(prices),
        "bb_width": bollinger_width(close),
        "ulcer": ulcer_index(close),
        "adx": adx(prices),
        "macd_hist": macd_hist(prices),
        "mfi": mfi(prices),
        "cmf": cmf(prices),
        "obv": obv_change(prices),
    })


#6: Label = future to forecast
def make_label(prices, h=96):
    """Return from the next open to h bars later, last h+1 rows are dropped"""
    open_ = prices["Open"]
    entry_ = open_.shift(-1)
    exit_ = open_.shift(-1 -h)
    return (exit_ / entry_ - 1).iloc[:-(h+1)].rename("label")
