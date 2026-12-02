"""Turn clean monthly data into model features and the prediction target.

Owner: Member 1 (Philip) (Data & Features Engineer).

Input:  the DataFrame from data.load_clean()
Output: one DataFrame, same monthly index, holding every feature column
        plus the target column TARGET, with incomplete rows removed.

All returns and yields are decimal fractions (0.05 means 5%). Features
use current or earlier market prices and lagged economic observations.
The reporting lags are assumptions, not a guarantee of real-time data
availability: the historical CSV does not contain publication vintages.
"""

import numpy as np
import pandas as pd

import config

TARGET = "next_ret"
FEATURES: list[str] = [
    "ret_1m",
    "ret_3m",
    "ret_12m",
    "volatility_12m",
    "earnings_yield",
    "dividend_yield",
    "inflation_12m",
    "long_rate",
    "pe10_lagged",
]

# Use the previous month's CPI and interest rate, rather than assuming
# the current month's published values are already available.
MACRO_LAG_MONTHS = 1


def _monthly_grid(df: pd.DataFrame) -> pd.DataFrame:

    """Insert missing calendar months so shifts count months, not rows."""

    if df.empty:
        return df

    months = pd.date_range(df.index.min(), df.index.max(), freq="MS", name=df.index.name)
    
    return df.reindex(months)


def make_target(df: pd.DataFrame) -> pd.Series:

    """Next month's price return: price(t+1) / price(t) - 1.

    The last month (or a month with no following calendar month) has no
    known target. The returned Series has the original index.
    """

    price = _monthly_grid(df)["price"]
    target = price.shift(-1) / price - 1
    return target.reindex(df.index).rename(TARGET)


def make_features(df: pd.DataFrame) -> pd.DataFrame:

    """Build backward-looking market and lagged economic features.

    Keep the original index and column order. Missing observations or
    insufficient history are left missing for build_dataset() to remove.
    """

    monthly = _monthly_grid(df)
    price = monthly["price"]
    lag = config.REPORTING_LAG_MONTHS

    result = pd.DataFrame(index=monthly.index)

    # Market momentum and risk: all windows end at month t.
    result["ret_1m"] = price / price.shift(1) - 1
    result["ret_3m"] = price / price.shift(3) - 1
    result["ret_12m"] = price / price.shift(12) - 1
    result["volatility_12m"] = result["ret_1m"].rolling(12).std()

    # Fundamentals: use older reported values and the current price.
    result["earnings_yield"] = monthly["earnings"].shift(lag) / price
    result["dividend_yield"] = monthly["dividend"].shift(lag) / price

    # CPI inflation: year-over-year change in the lagged CPI series.
    cpi = monthly["cpi"].shift(MACRO_LAG_MONTHS)
    result["inflation_12m"] = cpi / cpi.shift(12) - 1
    result["long_rate"] = monthly["long_rate"].shift(MACRO_LAG_MONTHS)

    # PE10 incorporates earnings, so lag it too rather than using PE10(t).
    result["pe10_lagged"] = monthly["pe10"].shift(lag)

    return result.reindex(df.index)[FEATURES]


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:

    """Combine features and target, dropping incomplete/non-finite rows."""

    table = make_features(df).join(make_target(df))
    return table.replace([np.inf, -np.inf], np.nan).dropna()
