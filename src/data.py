"""Data loading helpers for DRW Crypto Market Prediction (CENG313 Assignment 1)."""
import numpy as np
import pandas as pd

MARKET_COLS = ['bid_qty', 'ask_qty', 'buy_qty', 'sell_qty', 'volume']
TARGET = 'label'


def load_data(path, columns=None):
    """Read a parquet file and convert float64 columns to float32 to halve memory use."""
    df = pd.read_parquet(path, columns=columns)
    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = df[col].astype('float32')
    return df


def anonymous_cols(df):
    """Return the anonymous feature names (X1, X2, ...)."""
    return [c for c in df.columns if c.startswith('X')]


def clean_infinite(df):
    """Replace +inf / -inf with NaN so they are treated as missing values."""
    return df.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- Assignment 2

def add_features(df):
    """Row-wise engineered features from the 5 market columns.

    They only use values of the same minute, so they can be computed
    for the test set too (even if its timestamps are hidden or shuffled).
    """
    eps = 1e-6
    out = pd.DataFrame(index=df.index)
    # order-flow imbalance: +1 = only buying, -1 = only selling
    out['imbalance'] = (df['buy_qty'] - df['sell_qty']) / (df['buy_qty'] + df['sell_qty'] + eps)
    # order-book imbalance: more quantity waiting to buy (bid) or to sell (ask)?
    out['book_imbalance'] = (df['bid_qty'] - df['ask_qty']) / (df['bid_qty'] + df['ask_qty'] + eps)
    # log(1 + x) of the heavy-tailed quantities (EDA: right-skewed)
    for col in MARKET_COLS:
        out[f'log_{col}'] = np.log1p(df[col])
    return out.astype('float32')
