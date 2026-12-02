"""Project-wide settings. Owner: Clinton (ML Lead)."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
DATASET_CSV = PROCESSED_DIR / "dataset.csv"      # features + target table
RESULTS_DIR = ROOT / "results"

DATA_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"

# Files written by run_pipeline.py
METRICS_CSV = RESULTS_DIR / "metrics.csv"
PREDICTIONS_CSV = RESULTS_DIR / "predictions.csv"
IMPORTANCE_CSV = RESULTS_DIR / "feature_importance.csv"
COEFFICIENTS_CSV = RESULTS_DIR / "linear_coefficients.csv"
EXPERIMENT_LOG = RESULTS_DIR / "experiment_log.csv"   # one row per model per run
MODELS_FILE = RESULTS_DIR / "models.joblib"           # read by the app
PLOT_PRED_VS_ACTUAL = RESULTS_DIR / "predicted_vs_actual.png"
PLOT_IMPORTANCE = RESULTS_DIR / "feature_importance.png"

# ---------------------------------------------------------------- data split
# Decided at the team meeting. Dates are month starts, both ends included.
# Months that fall between two sets (none at the moment) are left out.
TRAIN_START, TRAIN_END = "1950-01-01", "2004-12-01"
VAL_START, VAL_END = "2005-01-01", "2014-12-01"
TEST_START, TEST_END = "2015-01-01", "2025-12-01"
# Note: the dataset's economic columns stop in June 2023, so the test set
# effectively ends at mid-2023 (the last month with a next-month return).

# ---------------------------------------------------------------- features
# Earnings and dividends are published months after the period they cover.
# features.py should lag them by this many months so no future data leaks in.
REPORTING_LAG_MONTHS = 3

# ---------------------------------------------------------------- models
RANDOM_SEED = 42
N_TUNING_FOLDS = 5    # used by split.tuning_folds()


def check_split_dates() -> None:
    """Fail early if the split dates overlap or are out of order.

    Called at the start of run_pipeline.py.
    """
    import pandas as pd

    bounds = [pd.Timestamp(d) for d in
              (TRAIN_START, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END)]
    if bounds != sorted(bounds):
        raise ValueError("config.py split dates must run train -> validation -> test, "
                         "with no overlaps")
    if not (bounds[1] < bounds[2] and bounds[3] < bounds[4]):
        raise ValueError("config.py: each set must end before the next one starts")