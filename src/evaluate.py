"""The baseline model and the one shared scoring function.

Owner: Clinton (ML Lead).

Every model in the project is scored with evaluate(), so comparisons are fair.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


class HistoricalMeanBaseline:
    """Baseline from the project plan: always predicts the average monthly
    return seen in the training data.

    Follows the scikit-learn style so it's used exactly like the real models:
        fit(X, y) -> self
        predict(X) -> array with one prediction per row of X
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if y.size == 0 or np.isnan(y).any():
            raise ValueError("HistoricalMeanBaseline.fit() needs a non-empty target with no missing values")
        self.mean_ = float(y.mean())
        return self

    def predict(self, X):
        if not hasattr(self, "mean_"):
            raise RuntimeError("call fit() before predict()")
        return np.full(len(X), self.mean_)


def evaluate(name: str, y_true, y_pred, baseline_pred) -> dict:
    """Score one model's predictions on the validation or test months.

    Returns a dict:
        model           the name passed in
        rmse            root mean squared error (same units as returns; lower is better)
        mae             mean absolute error (lower is better)
        r2_vs_baseline  1 - (model's squared error / baseline's squared error).
                        Above 0 means the model beat the baseline; 0 means it tied;
                        below 0 means the baseline was better. This is the main score.
        direction_acc   share of months where the predicted sign (up or down)
                        matched what actually happened
        beats_baseline  True if r2_vs_baseline > 0
    """
    y_true, y_pred, baseline_pred = (np.asarray(a, dtype=float) for a in (y_true, y_pred, baseline_pred))
    if not (len(y_true) == len(y_pred) == len(baseline_pred)):
        raise ValueError(f"evaluate({name!r}): y_true, y_pred and baseline_pred must be the same length")
    if len(y_true) == 0:
        raise ValueError(f"evaluate({name!r}): nothing to score")
    if np.isnan(y_pred).any():
        raise ValueError(f"evaluate({name!r}): the predictions contain missing values")

    sse_model = float(np.sum((y_true - y_pred) ** 2))
    sse_baseline = float(np.sum((y_true - baseline_pred) ** 2))
    r2_vs_baseline = 1 - sse_model / sse_baseline if sse_baseline > 0 else float("nan")

    return {
        "model": name,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2_vs_baseline": float(r2_vs_baseline),
        "direction_acc": float(np.mean(np.sign(y_pred) == np.sign(y_true))),
        "beats_baseline": bool(r2_vs_baseline > 0),
    }
