# Day 1: Statistics

**Question:** is Bitcoin's average daily return different from 0? (1,613 days, 2018-08 to 2022-12, code in `notebooks/00_statistics.ipynb`)

**1. ADF: is there a stable mean to test?**
Model: `y_t = c + φ · y_(t-1) + e_t`. H0: φ = 1 (unit root, random walk). H1: φ < 1 (returns to a fixed mean).
- Log price: p = 0.691, can't reject H0. Price behaves like a random walk.
- Log return: p < 0.001, reject H0. No unit root, so I can treat the mean as constant.
- ADF does not check the variance, so it does not prove that returns are stationary.

**2. Histogram and QQ plot: what do returns look like?**
Very fat tails: kurtosis 23 (normal: 3). The t-test still works, because an average of 1,613 days is close to normal.

**3. t-test: is the mean 0?**
H0: mean = 0. Mean = 0.12% per day, t = 1.30, p = 0.194, 95% range -0.06% to +0.30%.
Can't reject H0. This does not prove that the mean is 0: at a Sharpe of 0.61, I need about 10 years of data to reach t = 1.96, and I have 4.4.

**4. Newey-West: can I trust the standard error (SE)?**
The normal SE assumes uncorrelated observations. Newey-West corrects the SE for correlation; the mean stays the same.

| Data | Normal SE | Newey-West SE | t |
|---|---|---|---|
| Daily return (7 lags) | 0.094% | 0.093% | 1.29 → 1.30 |
| 24h label on 15m bars (96 lags) | 0.009% | 0.075% | **12.53 → 1.58** |

Neighbouring 24h labels share 95 of their 96 steps, so the normal SE is far too small. Day 3 needs Newey-West for OLS. 96 lags is still a bit optimistic (192 lags: t = 1.43).

**Conclusion:** the mean return is positive, but the data can't separate it from 0.

# Day 2: Regression

**Step 7: features, label, time splits**
1. Built 13 features (X) and checked the 9 indicators against the `ta` library. All match, except OBV on bars with an unchanged close, where my rule is different on purpose.
2. Built the label (y): the return over the next 24 hours, which is what the models predict.
3. Split the data by time: walk-forward (with purge) and K-fold (with purge and embargo).
4. Tested for leakage: no feature uses future prices, and no training label ends inside a test fold.
5. ADF test on the 13 features: p < 0.001 for all, so none has a unit root.

**Step 8: regression (ongoing)**

**1. OLS on the first training window (2018-08 to 2019-12)**

Standard errors use Newey-West (96 lags), because the labels overlap.
- Single features: none of the 13 has p < 5%. The closest is `ret_1`, p = 5.2%.
- F-test, H0: all 13 coefficients = 0. p = 2.2%, reject H0.
- R² = 0.97%, but labels shifted to a wrong time give 1.02% on average. Luck alone explains this R².

The last two results disagree. The shifted labels is trusted more, because the F-test is not reliable with so few independent days (about 517). So there is no clear sign that the features predict the return.

**2. Ridge and LASSO: choose `alpha` inside each training window**
1. Try 13 values of `alpha`: 10² to 10⁸ for Ridge, 10⁻⁵ to 10⁻² for LASSO.
2. Split the training window by time into 5 train/validation pairs. Each one trains on the past and validates on the next block, with a 96-bar purge.
3. For each `alpha`, fit on the 5 pairs and average the 5 validation errors.
4. Keep the `alpha` with the smallest average error, and fit again on the whole training window.

**Result**: LASSO drops all 13 features in 11 of 12 windows and keeps one (vol_672, almost 0) in the other. Ridge picks the largest alpha in 8 of 12 windows, so its forecast is almost constant. Most of the time, the best model uses no features.
