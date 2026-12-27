"""Validation and baseline models (CENG313 Assignment 1)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


def pearson(y_true, y_pred):
    """Competition metric. Undefined (NaN) when the predictions are constant."""
    if np.std(y_pred) == 0:
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def time_split(df, valid_frac=0.2):
    """Use the LAST part of the time series as validation (no shuffling, to avoid peeking at the future)."""
    df = df.sort_index()
    cut = int(len(df) * (1 - valid_frac))
    return df.iloc[:cut], df.iloc[cut:]


def evaluate(name, y_true, y_pred):
    """One row of the results table."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {'model': name, 'pearson': pearson(y_true, y_pred), 'rmse': rmse}


def fit_predict(model, train, valid, features, target):
    """Fill NaN with the TRAIN median, fit on train, predict on valid."""
    med = train[features].median()
    X_tr = train[features].fillna(med)
    X_va = valid[features].fillna(med)
    model.fit(X_tr, train[target])
    return model, model.predict(X_va), med


def linear_model():
    return LinearRegression()


def ridge_model(alpha=1.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


# ---------------------------------------------------------------- Assignment 2

def time_folds(n):
    """Three expanding time folds. The last one is the Assignment 1 split (80% / 20%)."""
    borders = [(0.50, 0.65), (0.65, 0.80), (0.80, 1.00)]
    return [(int(n * a), int(n * b)) for a, b in borders]


def lgbm_model(**params):
    """LightGBM regressor with cautious settings for very noisy data."""
    from lightgbm import LGBMRegressor
    settings = dict(n_estimators=1000, learning_rate=0.03, num_leaves=31,
                    min_child_samples=500, subsample=0.7, subsample_freq=1,
                    colsample_bytree=0.5, reg_lambda=5.0, random_state=42,
                    n_jobs=-1, verbose=-1)
    settings.update(params)
    return LGBMRegressor(**settings)


def fit_lgbm(X, y, stop_frac=0.15):
    """Find the number of trees on the last part of the TRAINING rows, then refit on all of them.

    The validation rows are never used here, so their score stays honest.
    """
    import lightgbm as lgb
    cut = int(len(X) * (1 - stop_frac))
    probe = lgbm_model()
    probe.fit(X.iloc[:cut], y.iloc[:cut], eval_set=[(X.iloc[cut:], y.iloc[cut:])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    n_trees = max(probe.best_iteration_ or 1, 1)
    return lgbm_model(n_estimators=n_trees).fit(X, y)


def zscore(pred):
    """Put predictions on one scale so that two models can be averaged."""
    pred = np.asarray(pred, dtype='float64')
    return (pred - pred.mean()) / (pred.std() + 1e-12)
