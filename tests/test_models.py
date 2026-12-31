"""Check the models on made-up features, where the right answer is known"""
import numpy as np
import pandas as pd 

import pytest

from models import ALPHAS, coefficients, make_model, join_forecasts


def make_data(n=3000, effect=0.01):
    """3 random features, only the first one moves the label"""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    return X, effect * X[:, 0] + rng.normal(0, 0.03, n)


def test_ridge_shrinks_and_lasso_cuts_like_the_hand_example():
    X = np.array([[-1.0], [1.0]] * 500)                                 # mean 0, std 1, n = 1000
    y = 0.003 * X[:, 0]                                                 # OLS coefficient = 0.003
    pipeline = make_model("ridge").estimator.set_params(ridge__alpha=1000)
    assert pipeline.fit(X, y)[-1].coef_ == pytest.approx([0.0015])      # 0.003 * 1000 / (1000 + 1000)
    pipeline = make_model("lasso").estimator.set_params(lasso__alpha=0.001)
    assert pipeline.fit(X, y)[-1].coef_ == pytest.approx([0.002])       # 0.003 - 0.001
    pipeline = make_model("lasso").estimator.set_params(lasso__alpha=0.004)
    assert pipeline.fit(X, y)[-1].coef_ == pytest.approx([0])           # 0.003 < 0.004: dropped


@pytest.mark.parametrize("name", ["ols", "ridge", "lasso"])
def test_every_model_finds_the_real_feature(name):
    coef = coefficients(make_model(name).fit(*make_data()))
    assert coef[0] == pytest.approx(0.01, abs=0.002)
    assert np.abs(coef[1:]).max() < 0.002


def test_lasso_can_drop_everything():
    X, y = make_data()
    pipeline = make_model("lasso").estimator.set_params(lasso__alpha=ALPHAS["lasso"][-1] * 2)
    assert (pipeline.fit(X, y)[-1].coef_ == 0).all()


def test_alpha_is_chosen_on_later_rows_with_a_purge():
    for train, check in make_model("lasso").cv.split(np.zeros(3000)):
        assert check[0] - train[-1] == 97                               # 96 rows dropped in between, as in walk_forward


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        make_model("forest")


class AlwaysSays:
    """A fake model with one fixed forecast"""
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_each_fold_is_forecast_by_its_own_model():
    X = pd.DataFrame({"a": range(5)}, index=pd.date_range("2020-01-01", periods=5, tz="UTC"))
    forecast = join_forecasts([AlwaysSays(1), AlwaysSays(2)], X, [np.array([1, 2]), np.array([3, 4])])
    assert forecast.tolist() == [1, 1, 2, 2]
    assert forecast.index.equals(X.index[1:])                           # row 0 is training only