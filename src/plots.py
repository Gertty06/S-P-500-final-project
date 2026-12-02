"""Charts for the report.

Owner: Member 3 (Visula) (ML Engineer, linear regression & visualization).

The project plan names two plots. Save every plot as a PNG in config.RESULTS_DIR.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd


def plot_predicted_vs_actual(predictions: pd.DataFrame, path) -> None:
    """Line plot of predicted vs. actual monthly returns over the test years.

    predictions: monthly index; one column "actual" plus one column per model
    (for example "baseline", "linear", "forest").
    """
    fig, ax = plt.subplots(figsize=(11, 5))

    # actual returns in grey, behind the model lines
    ax.plot(predictions.index, predictions["actual"] * 100,
            color="grey", alpha=0.5, linewidth=1, label="actual")

    for column in predictions.columns:
        if column != "actual":
            ax.plot(predictions.index, predictions[column] * 100,
                    linewidth=1.8, label=column)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Month")
    ax.set_ylabel("Monthly return (%)")
    ax.set_title("Predicted vs. actual monthly S&P 500 returns (test years)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    _save(fig, path)


def plot_feature_importance(importance: pd.Series, path) -> None:
    """Bar chart of which economic indicators influenced returns the most.

    importance: the Series from random_forest.feature_importance().
    """
    importance = importance.sort_values()  # biggest bar ends up at the top

    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(importance))))
    ax.barh(importance.index, importance.values)
    ax.set_xlabel("Importance")
    ax.set_title("Which indicators influenced returns the most")
    ax.grid(True, axis="x", alpha=0.3)

    _save(fig, path)


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)