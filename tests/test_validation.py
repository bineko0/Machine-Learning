import numpy as np
import pandas as pd
import pytest

from features import make_label
from validation import PurgedKFold, walk_forward

DAYS = pd.date_range("2020-01-01", "2020-04-30", freq="D", tz="UTC")       #121 daily bars: 31 + 29 + 31 + 30


def ends(split):
    """First and last row of train and test"""
    train, test = split
    return [int(train[0]), int(train[-1]), int(test[0]), int(test[-1])]


def test_walk_forward_expanding_matches_hand_example():
    folds = list(walk_forward(DAYS, first_test="2020-03-01", test_months=1, h=2))
    assert [ends(fold) for fold in folds] == [[0, 57, 60, 90], [0, 88, 91, 120]]        #March 1 is row 60


def test_walk_forward_rolling_matches_hand_example():
    folds = list(walk_forward(DAYS, first_test="2020-03-01", test_months=1, train_months=1, h=2))
    assert [ends(fold) for fold in folds] == [[31, 57, 60, 90], [60, 88, 91, 120]]


def test_purged_kfold_matches_hand_example():
    folds = list(PurgedKFold(n_splits=4, h=2, embargo=1).split(np.zeros(20)))
    train, test = folds[1]
    assert test.tolist() == [5, 6, 7, 8, 9]
    assert train.tolist() == [0, 1, 2] + [13, 14, 15, 16, 17, 18, 19]


def test_purged_kfold_tests_every_row_once():
    folds = PurgedKFold(n_splits=4, h=2, embargo=1).split(np.zeros(20))
    assert np.concatenate([test for _, test in folds]).tolist() == list(range(20))


BARS = pd.date_range("2018-08-01", "2022-12-31 23:45", freq="15min", tz="UTC")     #the real development bars
LABELED = BARS[:-97]
SPLITS = {
    "expanding": list(walk_forward(LABELED)),
    "rolling": list(walk_forward(LABELED, train_months=12)),
    "fixed": list(walk_forward(LABELED, first_test="2022-01-01", test_months=12)),
    "k-fold": list(PurgedKFold().split(LABELED)),
}


def count_leaks(train, test):
    """Erase every open the test labels use: how many training labels are lost?"""
    prices = pd.DataFrame({"Open": 100.0}, index=BARS)
    prices.iloc[test[0] + 1:test[-1] + 98] = np.nan             #first entry to last exit, Open[t+1] to Open[t+97]
    return int(make_label(prices).iloc[train].isna().sum())


@pytest.mark.parametrize("name", SPLITS)
def test_no_training_label_ends_inside_a_test_fold(name):
    assert len(SPLITS[name]) > 0                                #no folds would pass without checking anything
    for train, test in SPLITS[name]:
        assert count_leaks(train, test) == 0


def test_leak_check_catches_a_purge_1_bar_too_short():
    folds = walk_forward(LABELED, h=95)
    assert [count_leaks(*fold) for fold in folds] == [1] * 6
    folds = PurgedKFold(h=95, embargo=0).split(LABELED)
    assert [count_leaks(*fold) for fold in folds] == [1, 2, 2, 2, 1]