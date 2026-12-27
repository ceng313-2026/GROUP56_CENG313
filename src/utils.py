"""EDA helper functions (CENG313 Assignment 1)."""
import numpy as np
import pandas as pd


def memory_mb(df):
    """Memory used by a DataFrame in MB."""
    return df.memory_usage(deep=True).sum() / 1024 ** 2


def missing_report(df):
    """Columns that have missing values: count and percentage, largest first."""
    counts = df.isnull().sum()
    report = pd.DataFrame({'missing': counts, 'percent': 100 * counts / len(df)})
    return report[report['missing'] > 0].sort_values('missing', ascending=False)


def infinite_report(df):
    """Number of +/-inf values per numeric column (only columns that have any)."""
    num = df.select_dtypes('number')
    counts = np.isinf(num).sum()
    return counts[counts > 0].sort_values(ascending=False)


def constant_columns(df):
    """Columns with a single unique value: they carry no information."""
    return [c for c in df.columns if df[c].nunique(dropna=False) <= 1]


def top_correlations(df, target, k=20):
    """Pearson correlation of every numeric feature with the target, top k by absolute value."""
    corr = df.drop(columns=[target]).corrwith(df[target])
    return corr.reindex(corr.abs().sort_values(ascending=False).index).head(k)


# ---------------------------------------------------------------- Assignment 2

def correlations(df, target_values, columns):
    """Pearson correlation of each column with the target, one column at a time (low memory).

    Returns the correlations sorted by absolute value; constant columns are left out.
    """
    y = np.asarray(target_values, dtype='float64')
    y = (y - y.mean()) / y.std()
    result = {}
    for col in columns:
        x = df[col].to_numpy(dtype='float64')
        std = x.std()
        if std > 0:
            result[col] = float(((x - x.mean()) / std * y).mean())
    corr = pd.Series(result)
    return corr.reindex(corr.abs().sort_values(ascending=False).index)


def drop_redundant(df, ranked, k=100, max_corr=0.95, step=10):
    """Walk down the ranked features and keep one only if it is not a near-copy of a kept one.

    Correlations between features are measured on every `step`-th row to save time.
    """
    between = df.iloc[::step][ranked].corr().abs()
    kept = []
    for col in ranked:
        if all(between.loc[col, other] < max_corr for other in kept):
            kept.append(col)
        if len(kept) == k:
            break
    return kept
