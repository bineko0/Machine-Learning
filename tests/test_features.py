import pandas as pd
import numpy as np
import pytest

import features
from engine import run_backtest

def make_prices(closes):
    times = pd.date_range("2020-01-01", periods=len(closes), freq="15min", tz="UTC", name="open_time")
    return pd.DataFrame({"Close": closes}, index=times)


def test_features_match_hand_example():
    prices = make_prices([100.0, 110.0, 99.0])
    close = prices["Close"]
    assert features.log_return(close, 1).iloc[-1] == pytest.approx(-0.10536, abs=1e-5)
    assert features.log_return(close, 2).iloc[-1] == pytest.approx(-0.01005, abs=1e-5)
    assert features.volatility(close, window=2).iloc[-1] == pytest.approx(0.14190, abs=1e-5)
    assert features.sma_ratio(close, fast=2, slow=3).iloc[-1] == pytest.approx(0.01456, abs=1e-5)
    assert features.rsi(prices, period=2).iloc[-1] == pytest.approx(47.619, abs=1e-3)
    assert features.bollinger_width(close, window=3).iloc[-1] == pytest.approx(0.19288, abs=1e-5)
    assert features.ulcer_index(close, window=2).iloc[-1] == pytest.approx(7.0711, abs=1e-4)


def make_bars():
    """4 bars, the last one without trades"""
    times = pd.date_range("2020-01-01", periods=4, freq="15min", tz="UTC", name="open_time")
    return pd.DataFrame({
        "High":   [102.0, 106.0, 105.0, 100.0],
        "Low":    [98.0, 100.0, 99.0, 100.0],
        "Close":  [100.0, 105.0, 100.0, 100.0],
        "volume": [10.0, 20.0, 30.0, 0.0],
    }, index=times)


def test_high_low_volume_features_match_hand_example():
    bars = make_bars().iloc[:3]
    assert features.atr(bars, period=2).iloc[-1] == pytest.approx(5.5)
    assert features.adx(bars, period=2).iloc[-1] == pytest.approx(66.667, abs=1e-3)
    assert features.macd_hist(bars, fast=1, slow=2, signal=2, period=2).iloc[-1] == pytest.approx(-0.16835, abs=1e-5)
    assert features.mfi(bars, window=2).iloc[-1] == pytest.approx(40.548, abs=1e-3)
    assert features.cmf(bars, window=2).iloc[-1] == pytest.approx(-0.13333, abs=1e-5)
    assert features.obv_change(bars, window=2).iloc[-1] == pytest.approx(-0.2)


def test_bar_without_trades_is_neutral():
    bars = make_bars()
    assert features.cmf(bars, window=2).iloc[-1] == pytest.approx(-20 / 30)     #the empty bar adds 0, bar 3 still counts
    assert features.cmf(bars, window=1).iloc[-1] == 0                           #no volume in the whole window
    assert features.mfi(bars, window=1).iloc[-1] == 50


def test_first_bars_are_nan_not_filled():
    prices = make_prices([100.0 + i % 7 for i in range(3000)])
    prices["High"], prices["Low"], prices["volume"] = prices["Close"] + 1, prices["Close"] - 1, 5.0
    first_valid = features.make_features(prices).notna().to_numpy().argmax(axis=0)
    #ret_1, ret_96, ret_2880, vol_672, sma_ratio, rsi, bb_width, ulcer, adx, macd_hist, mfi, cmf, obv
    assert first_valid.tolist() == [1, 96, 2880, 672, 49, 14, 19, 26, 26, 33, 13, 19, 96]


def make_opens(opens):
    times = pd.date_range("2020-01-01", periods=len(opens), freq="15min", tz="UTC", name="open_time")
    return pd.DataFrame({"Open": opens, "Close": opens}, index=times)


OPENS = [100.0, 100.0, 110.0, 121.0, 99.0, 110.0, 99.0, 88.0, 110.0, 132.0]


def test_label_matches_hand_example():
    prices = make_opens(OPENS)
    label = features.make_label(prices, h=2)
    assert label.tolist() == pytest.approx([0.21, -0.10, -1/11, 0.0, -0.20, 1/9, 0.5])
    assert label.index.equals(prices.index[:7])                 #10 bars - (2 + 1) = 7 labels


def test_label_equals_engine_return():
    """check the label is what the engine earns when it holds for h bars"""
    prices = make_opens(OPENS)
    prices["Close"] = [101.0, 104.0, 120.0, 100.0, 105.0, 101.0, 90.0, 100.0, 130.0, 131.0]
    label = features.make_label(prices, h=2)
    for t in range(len(label)):
        signal = pd.Series(0, index=prices.index)
        signal.iloc[t:t + 2] = 1                                #signal at the close of t => in at the open of t+1
        result = run_backtest(prices, signal, cost_rate=0)
        assert result["equity_gross"].iloc[-1] - 1 == pytest.approx(label.iloc[t])


def make_random_bars(n=3200):
    """Random bars, long enough for the 2,880-bar return"""
    rng = np.random.default_rng(0)
    close = 100 * np.exp(rng.normal(0, 0.004, n).cumsum())
    open_ = np.append(100, close[:-1])                          #each bar opens at the last close
    times = pd.date_range("2020-01-01", periods=n, freq="15min", tz="UTC", name="open_time")
    return pd.DataFrame({
        "Open": open_,
        "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n)),
        "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n)),
        "Close": close,
        "volume": rng.uniform(1, 10, n),
    }, index=times)


def changed_columns(make, prices, t):
    """Change every bar after t: which columns are different at t or before?"""
    other = prices.copy()
    other.iloc[t + 1:] = prices.iloc[t + 1:].to_numpy()[::-1] * 3       #a completely different future
    old, new = make(prices).iloc[:t + 1], make(other).iloc[:t + 1]
    return [name for name in old if not old[name].equals(new[name])]


@pytest.mark.parametrize("t", [2900, 3000, 3150])
def test_features_have_no_lookahead(t):
    assert changed_columns(features.make_features, make_random_bars(), t) == []


def test_lookahead_check_catches_cheats():
    def make_cheats(prices):
        close = prices["Close"]
        return pd.DataFrame({
            "honest": close.shift(26),
            "chikou": close.shift(-26),                         #Ichimoku: the close moved 26 bars back
            "centered": close.rolling(5, center=True).mean(),   #uses 2 future bars
            "scaled": close / close.max(),                      #uses the highest close of all time
        })
    assert changed_columns(make_cheats, make_random_bars(), 3000) == ["chikou", "centered", "scaled"]