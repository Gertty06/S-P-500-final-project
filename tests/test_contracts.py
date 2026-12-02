"""Checks each module must pass once it is implemented.

Each test is skipped until its owner removes the skip and writes the check.
"""
import numpy as np
import pandas as pd
import pytest

import config
from src import features
from src.data import load_clean


def test_features_do_not_use_the_future():

    """Removing later months must not change the features of earlier months."""

    df = load_clean().loc[:config.TRAIN_END]
    full = features.make_features(df)
    assert list(full.columns) == features.FEATURES
    pd.testing.assert_index_equal(full.index, df.index)
    assert full.dropna().shape[0] > 0

    # Check several cutoffs, not just the final row of the training period.
    for cutoff in (df.index[len(df) // 4], df.index[len(df) // 2], df.index[3 * len(df) // 4]):
        
        truncated = features.make_features(df.loc[:cutoff])
        pd.testing.assert_frame_equal(full.loc[:cutoff], truncated)

        # Changing later observations must not affect earlier features either.
        changed = df.copy()
        changed.loc[changed.index > cutoff] *= 10
        pd.testing.assert_frame_equal(full.loc[:cutoff], features.make_features(changed).loc[:cutoff])


def test_target_is_next_month_return():

    """TARGET at month t equals price(t+1) / price(t) - 1."""

    dates = pd.date_range("2000-01-01", periods=4, freq="MS", name="Date")
    df = pd.DataFrame({"price": [100.0, 110.0, 99.0, 99.0]}, index=dates)
    expected = pd.Series([0.1, -0.1, 0.0, np.nan], index=dates,
                         name=features.TARGET)
    pd.testing.assert_series_equal(features.make_target(df), expected)

    # A gap must not turn a two-month return into a one-month target.
    gapped = df.drop(dates[1])
    assert pd.isna(features.make_target(gapped).loc[dates[0]])


@pytest.mark.skip(reason="Member 2: enable once split.py is implemented")
def test_split_is_chronological():
    """Every training month comes before every test month."""


@pytest.mark.skip(reason="Member 2: enable once evaluate.py is implemented")
def test_baseline_predicts_training_mean():
    """The baseline predicts the training-set average for every test row."""
