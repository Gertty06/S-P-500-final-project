"""The user-facing app:  streamlit run app/app.py

Owner: Member 4 (ML Engineer, random forest & app). Skeleton: to be implemented.

Must show, in plain language for beginner investors:
    - the model's forecast and whether it points up or down
    - the recent price trend
    - how well the models did against the baseline on the test years
    - a clear note that this is an educational tool, not financial advice

Reads the models and results saved by run_pipeline.py; it does not train anything.
Note: the dataset's economic columns end in mid-2023, so say which month the
forecast is based on.
"""
import sys
from pathlib import Path

# Make sure the project root (config.py, src/) is importable from app/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

import config
from src import data, features

@st.cache_data
def load_data():
    """Load clean monthly data and saved metrics."""
    clean = data.load_clean()
    metrics = pd.read_csv(config.METRICS_CSV)
    return clean, metrics


@st.cache_resource
def load_models():
    """Load the saved models bundle from run_pipeline.py (no training)."""
    return joblib.load(config.MODELS_FILE)
def main():
    st.set_page_config(page_title="S&P 500 ML Predictor", layout="wide")

    # --- 1. Header & Disclaimer ---
    st.title("S&P 500 Next-Month Return Predictor")
    st.warning(
        "**Educational Tool Only — Not Financial Advice.** "
        "Stock market returns are highly unpredictable. This app demonstrates "
        "machine learning models trained on historical S&P 500 data and should "
        "not be used to make real investment decisions."
    )

    # Check that run_pipeline.py has been run first
    if not config.MODELS_FILE.exists() or not config.METRICS_CSV.exists():
        st.error("Saved results not found. Run `python run_pipeline.py --final` first.")
        st.stop()

    clean, metrics = load_data()
    bundle = load_models()
    models = bundle["models"]
    feature_cols = bundle["features"]

    # --- 2. Next-Month Forecast ---
    st.subheader("Next-Month Forecast")

    # Use make_features() so we include the latest month even without a known next_ret
    latest_features = features.make_features(clean)[feature_cols].dropna().iloc[[-1]]
    latest_date = latest_features.index[0]
    next_month = latest_date + pd.DateOffset(months=1)

    st.caption(
        f"Forecast for **{next_month:%B %Y}**, based on the latest complete economic "
        f"data available in the dataset (**{latest_date:%B %Y}**). "
        f"Models were evaluated on the **{bundle['stage']}** split."
    )

    col1, col2, col3 = st.columns(3)
    display_names = {
        "forest": "Random Forest",
        "linear": "Linear Regression (Ridge)",
        "baseline": "Historical Mean Baseline",
    }

    for col, key in zip((col1, col2, col3), ("forest", "linear", "baseline")):
        pred = float(models[key].predict(latest_features)[0])
        direction = "Up" if pred >= 0 else "Down"
        col.metric(
            label=display_names[key],
            value=f"{pred:+.2%}",
            delta=f"Points {direction}",
            delta_color="normal" if pred >= 0 else "inverse",
        )

    st.divider()

    # --- 3. Recent Price Trend ---
    st.subheader("Recent S&P 500 Price Trend")
    years = st.slider("Years to display", min_value=1, max_value=30, value=10)
    recent_prices = clean["price"].iloc[-(years * 12):]
    st.line_chart(recent_prices, y_label="S&P 500 Price")

    st.divider()

    # --- 4. Model Performance vs. Baseline ---
    st.subheader(f"Model Performance ({bundle['stage'].title()} Years)")
    st.write(
        "Each model is compared against the **Historical Mean Baseline** (guessing the "
        "training-set average return every month). Lower **RMSE/MAE** and higher "
        "**R² vs. Baseline** (above 0 means it beat the baseline) are better."
    )
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    # --- 5. Saved Charts ---
    chart_col1, chart_col2 = st.columns(2)
    if config.PLOT_PRED_VS_ACTUAL.exists():
        chart_col1.image(
            str(config.PLOT_PRED_VS_ACTUAL),
            caption="Predicted vs. Actual Monthly Returns",
            use_container_width=True,
        )
    if config.PLOT_IMPORTANCE.exists():
        chart_col2.image(
            str(config.PLOT_IMPORTANCE),
            caption="Random Forest Feature Importance",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
