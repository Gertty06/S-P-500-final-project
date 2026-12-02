"""Linear regression model.

Owner: Member 3 (Visula) (ML Engineer, linear regression & visualization).
"""
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.split import tuning_folds


def build_linear():
    """Return an untrained linear regression model with fit(X, y) and predict(X).

    The scaler is inside the pipeline, so it is fit on training data only.
    Scaling puts every feature on the same scale, so the coefficients
    can be compared with each other in explain_linear().
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])


def tune_linear(X_train, y_train):
    """Optional: choose the Ridge strength (alpha) using split.tuning_folds()
    on the training years only. Return the best model, already fitted.

    Ridge is linear regression with a penalty on large coefficients, which
    helps when the data is noisy. alpha = how strong that penalty is.
    """
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])
    search = GridSearchCV(
        pipeline,
        param_grid={"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
        cv=tuning_folds(),
        scoring="neg_mean_squared_error",
    )
    search.fit(X_train, y_train)
    print("Best Ridge alpha:", search.best_params_["model__alpha"])
    return search.best_estimator_


def explain_linear(model, feature_names) -> pd.Series:
    """Return one value per feature showing how it pushes the forecast
    up or down (coefficients on scaled features), largest first.

    Positive = higher value of the feature -> higher predicted return.
    Negative = higher value of the feature -> lower predicted return.
    Sorted by size, ignoring the sign.
    """
    coefs = pd.Series(model.named_steps["model"].coef_, index=feature_names)
    order = coefs.abs().sort_values(ascending=False).index
    return coefs[order]
