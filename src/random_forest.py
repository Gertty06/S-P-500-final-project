"""Random forest model.

Owner: Member 4 (ML Engineer, random forest & app). Skeleton: to be implemented.
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

import config
from src.split import tuning_folds

def build_forest():
    """Return an untrained random forest regressor with fit(X, y) and predict(X).

    Monthly returns are very noisy, so keep overfitting in mind when
    choosing tree depth and leaf size. Use the random seed from config.py.
    """
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=20,
        random_state=config.RANDOM_SEED,
        n_jobs=-2,
    )


def tune_forest(X_train, y_train):
    """Choose settings (e.g. depth, leaf size, number of trees) using
    split.tuning_folds() on the training years only. Return the best model.
    """
    base = RandomForestRegressor(
        random_state=config.RANDOM_SEED,
        n_jobs=-2,
    )
    param_grid = {
        "n_estimators": [100, 300],
        "max_depth": [2, 3, 5, 8],
        "min_samples_leaf": [10, 20, 40],
        "max_features": ["sqrt", 1.0],
    }
    search = GridSearchCV(
        base,
        param_grid=param_grid,
        cv=tuning_folds(),
        scoring="neg_mean_squared_error",
        n_jobs=-2,
    )
    search.fit(X_train, y_train)
    print("Best Random Forest params:", search.best_params_)
    return search.best_estimator_


def feature_importance(model, X, y) -> pd.Series:
    """Return one importance value per feature, largest first.

    This feeds the plan's bar chart of which indicators mattered most.
    """
    importances = pd.Series(
        model.feature_importances_,
        index=X.columns,
        name="importance",
    )
    return importances.sort_values(ascending=False)
