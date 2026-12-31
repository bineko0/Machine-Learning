"""The strategies: each one turns prices into a 0/1 signal"""

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """Turn prices into a signal: 1 = hold, 0 = stay out"""
    @abstractmethod
    def generate_signals(self, prices):
        """Return 0 or 1 for each time interval t, decided after that time interval t"""   
        #i.e. signal decided after candle t; later used for candle t+1


class BuyAndHold(Strategy):
    """Always hold."""
    def generate_signals(self, prices):                     #admit the above template
        return pd.Series(1, index=prices.index)


class SMACrossover(Strategy):
    """Hold while the fast average is above the slow average"""
    def __init__(self,fast=20,slow=50):
        if not 0 < fast < slow:
            raise ValueError(f"Need 0 < fast < slow, got fast={fast}, slow={slow}")
        self.fast = fast 
        self.slow = slow

    def generate_signals(self, prices):
        close = prices["Close"]                             #return column of close price
        sma_fast = close.rolling(self.fast).mean()
        sma_slow = close.rolling(self.slow).mean()
        return (sma_fast > sma_slow).astype(int)            #NaN give False => handling first 49 days


class RSIStrategy(Strategy):
    """Buy when RSI falls below buy_below, hold until it rises above sell_above"""
    def __init__(self, period = 14, buy_below=30, sell_above=70):
        if not (period > 0 and 0 < buy_below < sell_above < 100):
            raise ValueError(f"Need period > 0 and 0 < buy_below < sell_above < 100, got period = {period}, buy_below = {buy_below}, sell_above = {sell_above}")
        self.period = period
        self.buy_below = buy_below
        self.sell_above = sell_above

    def compute_rsi(self, prices):
        #see hand-written examples
        change = prices["Close"].diff()
        gain = change.clip(lower=0)
        loss = -change.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/self.period, adjust=False, min_periods=self.period).mean()
        avg_loss = loss.ewm(alpha=1/self.period, adjust=False, min_periods=self.period).mean()
        return 100 * avg_gain / (avg_gain + avg_loss)

    def generate_signals(self, prices):
        rsi = self.compute_rsi(prices)
        signal = pd.Series(float("nan"), index=prices.index)        #NaN = no decision yet
        signal[rsi < self.buy_below] = 1
        signal[rsi > self.sell_above] = 0
        return signal.ffill().fillna(0).astype(int)                 #ffill to avoid lookahead bias


class BollingerBands(Strategy):
    """Buy when the close falls below the lower band, hold until it rises above middle band"""
    def __init__(self, window=20, k=2):
        if not (window > 1 and k > 0):
            raise ValueError(f"Need window > 1 and k > 0, got window={window}, k={k}")
        self.window = window
        self.k = k

    def generate_signals(self, prices):
        close = prices["Close"]
        middle = close.rolling(self.window).mean()
        std = close.rolling(self.window).std(ddof=0)

        signal = pd.Series(float("nan"), index=prices.index)
        signal[close < middle - self.k * std] = 1
        signal[close > middle] = 0
        return signal.ffill().fillna(0).astype(int)


STRATEGIES = {
    "buy_and_hold": BuyAndHold,
    "sma": SMACrossover,
    "rsi": RSIStrategy,
    "bollinger": BollingerBands,
}


def make_strategy(cfg):
    """Build the strategy named in cfg["strategy"], with its params from cfg"""
    strategy = cfg["strategy"]
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}, choose from {list(STRATEGIES)}")
    params = cfg.get(strategy, {})
    return STRATEGIES[strategy](**params)


FORECAST_RULES = {"P1": 0, "P2": 0.003}
"""P1: no gap. P2: keep the position"""


def forecast_signal(forecast, rule):
    """Turn forecasts y into 0-1. P1: long when > 0 P2: buy > 0.3%, sell < 0"""
    if rule not in FORECAST_RULES:
        raise ValueError(f"Unknown rule {rule!r}, choose from {list(FORECAST_RULES)}")
    signal = pd.Series(float("nan"), index=forecast.index)
    signal[forecast > FORECAST_RULES[rule]] = 1
    signal[forecast < 0] = 0
    return signal.ffill().fillna(0).astype(int)