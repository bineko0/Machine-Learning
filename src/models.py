"""The regression models: scaling, and alpha chosen inside the training window"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS ={                                       # divide into 13 points
    "ridge": np.logspace(2, 8, 13),             # 100, 316, ..., 10^8
    "lasso": np.logspace(-5, -2, 13),           # 0.00001, ..., 0.01
}


def make_model(name, h=96):
    """An unfitted model: ols, ridge, or lasso"""
    if name == "ols":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name not in ALPHAS:
        raise ValueError(f"Unknown model {name!r}, choose from {['ols', *ALPHAS]}")
    model = {"ridge": Ridge(), "lasso": Lasso()}[name]
    return GridSearchCV(make_pipeline(StandardScaler(), model),         # model need to try
                        {f"{name}__alpha": ALPHAS[name]},               # try these alphas
                        cv=TimeSeriesSplit(n_splits=5,                  # divide train fold itself to 5 files
                                           gap=h),                      # still Purge
                        scoring="neg_mean_squared_error",               # score for each alpha = mean error of 5 files
                        n_jobs=8)     


def coefficients(fitted):
    """Effect of +1 std of each feature on the forecast"""
    best = getattr(fitted, "best_estimator_", fitted)           
    return best[-1].coef_

# model = make_model("lasso")                # 1. ra model rỗng
# model.fit(X.iloc[train], y.iloc[train])    # 2. thử 13 alpha, học xong
# model.best_params_                         #    ra dict 1 cặp: {'lasso__alpha': 0.001}
# model.best_params_["lasso__alpha"]         #    ra số alpha được chọn: 0.001
# coefficients(model)                        # 3. ra 13 số b, mỗi feature một số
# model.predict(X.iloc[test])                # 4. ra dự báo, mỗi nến 15 phút một số


def join_forecasts(models, X, tests):
    """Each fold's model forecasts its own test rows; the folds are joined into one series"""
    return pd.concat([pd.Series(model.predict(X.iloc[test]), index=X.index[test])
                      for model, test in zip(models, tests, strict=True)])