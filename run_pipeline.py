"""Run the whole project end to end. Owner: Clinton (ML Lead).

    python run_pipeline.py                     # develop: train on 1950-2004, score on 2005-2014
    python run_pipeline.py --note "added RSI"  # same, with a note in the experiment log
    python run_pipeline.py --final             # final: train on 1950-2014, score on the test years

Steps (each one calls the module that owns it):
    1. data.load_clean()                      Phillip (done)
    2. features.build_dataset()               Phillip
    3. split.time_split()                     Clinton
    4. fit baseline, linear and forest        Clinton, Visula, Jordan
    5. evaluate.evaluate() for every model    Clinton
    6. explain models and draw plots          Visula, Jordan
    7. save results and the experiment log    Clinton

If a step isn't built yet, the pipeline stops and says whose step it is.
Optional steps (tuning, explanations, plots) are skipped with a note instead.
"""
import argparse
import subprocess
from datetime import datetime

import joblib
import pandas as pd

import config
from src import data, evaluate, features, linear_model, plots, random_forest, split


# ------------------------------------------------------------------ helpers
def call(step: str, owner: str, fn, *args, optional: bool = False):
    """Run one step. Stop with a clear message if its owner hasn't built it yet."""
    try:
        return fn(*args)
    except NotImplementedError:
        if optional:
            print(f"  - skipped {step} ({owner} hasn't built it yet)")
            return None
        raise SystemExit(f"\nPipeline stopped at '{step}': waiting on {owner}. "
                         f"Everything before this step worked.")


def check_dataset(table: pd.DataFrame) -> None:
    """Make sure features.build_dataset() kept the contract in the README."""
    problems = []
    if not features.FEATURES:
        problems.append("features.FEATURES is empty")
    missing = [c for c in features.FEATURES if c not in table.columns]
    if missing:
        problems.append(f"feature columns missing from the table: {missing}")
    if features.TARGET not in table.columns:
        problems.append(f"target column '{features.TARGET}' is missing")
    if table.isna().any().any():
        problems.append("the table still has missing values")
    if not table.index.is_monotonic_increasing:
        problems.append("the table isn't sorted by date")
    if problems:
        raise SystemExit("build_dataset() output doesn't match the README contract:\n  - "
                         + "\n  - ".join(problems))


def check_split(parts) -> None:
    """Make sure split.time_split() returned 6 parts in the right time order."""
    if len(parts) != 6:
        raise SystemExit("time_split() must return (X_train, y_train, X_val, y_val, X_test, y_test)")
    X_train, _, X_val, _, X_test, _ = parts
    for name, X in [("training", X_train), ("validation", X_val), ("test", X_test)]:
        if len(X) == 0:
            raise SystemExit(f"time_split() returned an empty {name} set; check config.py dates")
    if not (X_train.index.max() < X_val.index.min() and X_val.index.max() < X_test.index.min()):
        raise SystemExit("time_split() sets overlap: training must end before validation, "
                         "and validation before test")


def period(X: pd.DataFrame) -> str:
    return f"{X.index.min():%Y-%m} to {X.index.max():%Y-%m} ({len(X)} months)"


def git_commit() -> str:
    """Short commit hash, so each logged run can be traced back to the code."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def fit_model(name: str, owner: str, build_fn, tune_fn, X, y):
    """Use the owner's tuning if it exists, otherwise their untuned model."""
    model = call(f"tune {name}", owner, tune_fn, X, y, optional=True)
    if model is None:
        model = call(f"build {name}", owner, build_fn)
        print(f"  - {name}: using untuned settings")
    else:
        print(f"  - {name}: using tuned settings")
    return model.fit(X, y)


def append_log(metrics: pd.DataFrame, info: dict) -> None:
    """Add one row per model to the experiment log (never overwrite it)."""
    rows = metrics.reset_index().assign(**info)
    first_cols = ["run_at", "stage", "model"]
    rows = rows[first_cols + [c for c in rows.columns if c not in first_cols]]
    header = not config.EXPERIMENT_LOG.exists()
    rows.to_csv(config.EXPERIMENT_LOG, mode="a", header=header, index=False)


# ------------------------------------------------------------------ pipeline
def main(argv=None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Run the S&P 500 ML pipeline")
    parser.add_argument("--final", action="store_true",
                        help="train on training + validation years and score on the test years")
    parser.add_argument("--note", default="", help="short note saved in the experiment log")
    args = parser.parse_args(argv)

    config.check_split_dates()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stage = "test" if args.final else "validation"

    print("1. Load data")
    clean = data.load_clean()
    print("  ", data.describe(clean))

    print("2. Build features and target (Phillip)")
    table = call("build_dataset", "Phillip", features.build_dataset, clean)
    check_dataset(table)
    table.to_csv(config.DATASET_CSV)
    print(f"   {len(features.FEATURES)} features, target '{features.TARGET}'")

    print("3. Split by time (Clinton)")
    parts = call("time_split", "Clinton", split.time_split, table)
    check_split(parts)
    X_train, y_train, X_val, y_val, X_test, y_test = parts
    print("   train:     ", period(X_train))
    print("   validation:", period(X_val))
    print("   test:      ", period(X_test))

    if args.final:
        print("\n   FINAL RUN: opening the test years. Only do this for the final comparison.")
        X_fit, y_fit = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
        X_eval, y_eval = X_test, y_test
    else:
        X_fit, y_fit, X_eval, y_eval = X_train, y_train, X_val, y_val
    print(f"   fitting on {period(X_fit)}; scoring on {stage} years")

    print("4. Fit models")
    baseline = call("baseline", "Clinton", lambda: evaluate.HistoricalMeanBaseline().fit(X_fit, y_fit))
    linear = fit_model("linear regression", "Visula",
                       linear_model.build_linear, linear_model.tune_linear, X_fit, y_fit)
    forest = fit_model("random forest", "Jordan",
                       random_forest.build_forest, random_forest.tune_forest, X_fit, y_fit)
    models = {"baseline": baseline, "linear": linear, "forest": forest}

    print(f"5. Score on the {stage} years (Clinton)")
    preds = pd.DataFrame({"actual": y_eval}, index=X_eval.index)
    for name, model in models.items():
        preds[name] = model.predict(X_eval)
    rows = [call("evaluate", "Clinton", evaluate.evaluate,
                 name, preds["actual"], preds[name], preds["baseline"])
            for name in models]
    metrics = pd.DataFrame(rows).set_index("model")
    print(metrics.round(4).to_string())

    print("6. Explain models and draw plots (Visula, Jordan)")
    coefs = call("explain_linear", "Visula", linear_model.explain_linear,
                 linear, features.FEATURES, optional=True)
    importance = call("feature_importance", "Jordan", random_forest.feature_importance,
                      forest, X_eval, y_eval, optional=True)
    call("plot_predicted_vs_actual", "Visula", plots.plot_predicted_vs_actual,
         preds, config.PLOT_PRED_VS_ACTUAL, optional=True)
    if importance is not None:
        call("plot_feature_importance", "Visula", plots.plot_feature_importance,
             importance, config.PLOT_IMPORTANCE, optional=True)

    print("7. Save results")
    metrics.to_csv(config.METRICS_CSV)
    preds.to_csv(config.PREDICTIONS_CSV)
    if coefs is not None:
        coefs.to_csv(config.COEFFICIENTS_CSV, header=["coefficient"])
    if importance is not None:
        importance.to_csv(config.IMPORTANCE_CSV, header=["importance"])
    run_at = datetime.now().isoformat(timespec="seconds")
    joblib.dump({
        "models": models,
        "features": list(features.FEATURES),
        "target": features.TARGET,
        "stage": stage,
        "fit_period": (str(X_fit.index.min().date()), str(X_fit.index.max().date())),
        "trained_at": run_at,
    }, config.MODELS_FILE)
    append_log(metrics, {
        "run_at": run_at,
        "stage": stage,
        "fit_period": f"{X_fit.index.min():%Y-%m}..{X_fit.index.max():%Y-%m}",
        "eval_period": f"{X_eval.index.min():%Y-%m}..{X_eval.index.max():%Y-%m}",
        "n_features": len(features.FEATURES),
        "features": ";".join(features.FEATURES),
        "commit": git_commit(),
        "note": args.note,
    })
    print(f"   saved to {config.RESULTS_DIR} "
          f"and added {len(metrics)} rows to the experiment log")
    return metrics


if __name__ == "__main__":
    main()
