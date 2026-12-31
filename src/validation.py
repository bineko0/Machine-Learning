"""Split the rows by time, so that no training label reaches into a test fold"""

import numpy as np
import pandas as pd

#1: Walk-forward: train on past, test on next months, move forward
def walk_forward(times, first_test="2020-01-01", test_months=6, train_months=None, h=96):
    """Yield (train, test) row numbers. train_months=None => expanding, 12 => rolling (last year only)"""
    start = pd.Timestamp(first_test, tz="UTC")
    while start <= times[-1]:
        end = start + pd.DateOffset(months=test_months)                             # 2020-01-01 => 2020-07-01
        first, stop = times.searchsorted(start), times.searchsorted(end)            # return location of that time first = 49728, stop = 67200
        if train_months is None:
            begin = 0
        else:
            begin = times.searchsorted(start - pd.DateOffset(months=train_months))  # train: before start test 12 months
        yield np.arange(begin, first-h), np.arange(first, stop)                     # (train, test)
        start = end


#2: Purge K-fold: every fold is test once, only for measureing overfit
class PurgedKFold:
    """K-fold in time order, without training rows that are too close to test fold"""
    def __init__(self, n_splits=5, h=96, embargo=1549):
        self.n_splits = n_splits                                                # fold (4)
        self.h = h                                                              # purge (2)
        self.embargo = embargo                                                  # embargo (1)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        """Yield (train, test) row numbers"""
        rows = np.arange(len(X))                                                # [0, 1, 2,..., 19]
        for test in np.array_split(rows, self.n_splits):                        # test = [5, 6, 7, 8, 9]
            before = rows[:max(test[0] - self.h, 0)]                            # [0, 1, 2]
            after = rows[test[-1] + 1 + self.h + self.embargo:]                 # [13, ..., 19]
            yield np.concatenate([before, after]), test

    #             0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19
    # fold 1  T  T  T  T  T  x  x  x  .  .  .  .  .  .  .  .  .  .  .  .
    # fold 2  .  .  .  x  x  T  T  T  T  T  x  x  x  .  .  .  .  .  .  .
    # fold 3  .  .  .  .  .  .  .  .  x  x  T  T  T  T  T  x  x  x  .  .
    # fold 4  .  .  .  .  .  .  .  .  .  .  .  .  .  x  x  T  T  T  T  T

    # T = test    . = train    x = not chosen