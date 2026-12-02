"""Split the dataset by time into training, validation and test sets.

Owner: Clinton (ML Lead).

Team decision: train 1950-2004, validate 2005-2014, test 2015 onward.
The dates live in config.py. Rows are never shuffled: every training month
comes before every validation month, which comes before every test month.
"""
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import config
from src import features


def time_split(data: pd.DataFrame):
    """Split the table from features.build_dataset() by date.

    Returns (X_train, y_train, X_val, y_val, X_test, y_test):
        X_* are DataFrames of the feature columns (features.FEATURES),
        y_* are Series of the target (features.TARGET).
    Uses config.TRAIN_START/END, VAL_START/END and TEST_START/END
    (both ends included).
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("time_split() needs a table indexed by date")
    if not data.index.is_monotonic_increasing:
        raise ValueError("time_split() needs the table sorted from oldest to newest")
    if not features.FEATURES:
        raise ValueError("features.FEATURES is empty, so there are no feature columns to split")
    missing = [c for c in [*features.FEATURES, features.TARGET] if c not in data.columns]
    if missing:
        raise KeyError(f"time_split(): columns missing from the table: {missing}")

    sets = {
        "training": data.loc[config.TRAIN_START:config.TRAIN_END],
        "validation": data.loc[config.VAL_START:config.VAL_END],
        "test": data.loc[config.TEST_START:config.TEST_END],
    }
    for name, part in sets.items():
        if part.empty:
            raise ValueError(f"time_split(): the {name} set is empty; check the dates in config.py "
                             f"against the data ({data.index.min():%Y-%m} to {data.index.max():%Y-%m})")

    train, val, test = sets.values()
    if not (train.index.max() < val.index.min() and val.index.max() < test.index.min()):
        raise ValueError("time_split(): the sets overlap; check the dates in config.py")

    X, y = list(features.FEATURES), features.TARGET
    return train[X], train[y], val[X], val[y], test[X], test[y]


def tuning_folds(n_splits: int | None = None) -> TimeSeriesSplit:
    """Cross-validation folds for tuning, used only inside the training years.

    Each fold trains on earlier months and validates on the block right after
    it, so tuning never peeks ahead. A one-month gap separates the two: the
    target of the last training month is next month's return, which would
    otherwise fall inside the validation block.
    """
    return TimeSeriesSplit(n_splits=n_splits or config.N_TUNING_FOLDS, gap=1)
