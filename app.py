"""Streamlit Web UI for Student Performance Prediction & AI Improvement System.

Reuses the machine learning pipeline, evaluation logic, visualization generator,
and Gemini / rule-based recommendation engine implemented in `main.py`.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from main import (
    DATA_PATH,
    OUTPUTS_DIR,
    PRIMARY_INPUT_FEATURES,
    TARGET_COLUMN,
    clean_dataset,
    generate_gemini_recommendations,
    generate_visualizations,
    load_dataset,
    predict_student_performance,
    train_and_evaluate_models,
)

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading dataset and training ML models...")
def load_pipeline_state() -> dict[str, Any]:
    """Load data, train models once, and ensure output charts exist."""
    df_raw = load_dataset(DATA_PATH)
    df_clean = clean_dataset(df_raw)
    results = train_and_evaluate_models(df_clean)

    expected_charts = [
        OUTPUTS_DIR / "score_distribution.png",
        OUTPUTS_DIR / "study_hours_analysis.png",
        OUTPUTS_DIR / "actual_vs_predicted.png",
        OUTPUTS_DIR / "feature_importance.png",
        OUTPUTS_DIR / "model_comparison.png",
    ]
    if not all(path.exists() for path in expected_charts):
        generate_visualizations(df_clean, results, OUTPUTS_DIR)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "results": results,
    }


def render_sidebar(state: dict[str, Any]) -> None:
    """Render sidebar with model info, thresholds, and optional session API key."""
    df_clean: pd.DataFrame = state["df_clean"]
    results: dict[str, Any] = state["results"]
    best_name: str = results["best_model_name"]
    best_metrics = results["metrics"][best_name]

    with st.sidebar:
        st.header("System Overview")
        st.success(f"**Selected Model:** {best_name}")
        col1, col2 = st.columns(2)
        col1.metric("Test R²", f"{best_metrics['R2']:.4f}")
        col2.metric("Test RMSE", f"{best_metrics['RMSE']:.4f}")

        st.markdown(
            f"**Dataset:** `{len(df_clean):,}` records, `{df_clean.shape[1]}` columns  \n"
            f"**Target:** `{TARGET_COLUMN}`"
        )

        st.divider()
        st.subheader("Gemini AI Configuration")
        env_key_present = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        session_key = st.text_input(
            "GEMINI_API_KEY (optional session override)",
            type="password",
            help="Leave blank to use the GEMINI_API_KEY environment variable or rule-based fallback.",
        )
        if session_key.strip():
            os.environ["GEMINI_API_KEY"] = session_key.strip()
            st.info("Session API key set (not saved to disk).")
        elif env_key_present:
            st.success("Using GEMINI_API_KEY from environment.")
        else:
            st.warning("No GEMINI_API_KEY detected. Using rule-based fallback.")

        st.divider()
        st.subheader("Performance Thresholds")
        st.markdown(
            "- **Excellent:** `>= 75.00`\n"
            "- **Good:** `70.00 – 74.99`\n"
            "- **Average:** `65.00 – 69.99`\n"
            "- **Needs Improvement:** `< 65.00`"
        )
        st.caption(
            "Note: These are project-defined thresholds calibrated to this dataset, "
            "not official academic grading standards."
        )


def build_feature_widget(
    feature_name: str,
    meta: dict[str, Any],
) -> Any:
    """Create a Streamlit input widget matching a dataset feature's metadata."""
    label = feature_name.replace("_", " ")
    if meta["type"] == "numeric":
        min_val = int(round(meta["min"]))
        max_val = int(round(meta["max"]))
        default_val = int(round(meta["default"]))
        return st.slider(
            label,
            min_value=min_val,
            max_value=max_val,
            value=default_val,
            step=1,
            key=f"input_{feature_name}",
        )

    options: list[str] = meta["options"]
    default_val = str(meta["default"])
    default_idx = options.index(default_val) if default_val in options else 0
    return st.selectbox(
        label,
        options=options,
        index=default_idx,
        key=f"input_{feature_name}",
    )


def render_prediction_tab(state: dict[str, Any]) -> None:
    """Render interactive student prediction form and recommendation display."""
    results: dict[str, Any] = state["results"]
    metadata: dict[str, dict[str, Any]] = results["feature_metadata"]
    defaults: dict[str, Any] = results["feature_defaults"]

    available_primary = [f for f in PRIMARY_INPUT_FEATURES if f in metadata]
    other_features = [f for f in metadata if f not in available_primary]

    st.subheader("Enter Student Information")
    st.write(
        "Adjust the key academic and lifestyle factors below to predict the student's "
        "exam score and generate personalized improvement guidance."
    )

    with st.form("student_prediction_form"):
        col_left, col_right = st.columns(2)
        student_data = dict(defaults)

        for idx, feat in enumerate(available_primary):
            target_col = col_left if idx % 2 == 0 else col_right
            with target_col:
                val = build_feature_widget(feat, metadata[feat])
                student_data[feat] = float(val) if metadata[feat]["type"] == "numeric" else val

        with st.expander(f"Optional: Customize Remaining {len(other_features)} Background Factors"):
            bg_left, bg_right = st.columns(2)
            for idx, feat in enumerate(other_features):
                target_col = bg_left if idx % 2 == 0 else bg_right
                with target_col:
                    val = build_feature_widget(feat, metadata[feat])
                    student_data[feat] = float(val) if metadata[feat]["type"] == "numeric" else val

        submitted = st.form_submit_button(
            "Predict Exam Score & Get Recommendations",
            type="primary",
            width="stretch",
        )

    if submitted:
        predicted_score, category = predict_student_performance(
            student_data, results["best_pipeline"]
        )
        rf_score, _ = predict_student_performance(
            student_data, results["models"]["Random Forest Regressor"]
        )

        with st.spinner("Generating personalized recommendations..."):
            recommendations, source = generate_gemini_recommendations(
                student_data, predicted_score, category
            )

        st.divider()
        st.subheader("Prediction Results")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"Predicted Score ({results['best_model_name']})",
            f"{predicted_score:.2f}",
        )
        m2.metric("Performance Category", category)
        m3.metric("Random Forest Estimate", f"{rf_score:.2f}")
        m4.metric(
            "Recommendation Source",
            "Gemini AI" if source == "gemini" else "Rule-Based",
        )

        st.caption(
            "Disclaimer: Predictions are statistical estimates from historical patterns "
            "and do not guarantee actual marks. Performance categories use project-defined thresholds."
        )

        if source == "gemini":
            st.success("Personalized Recommendations — Powered by Google Gemini")
        else:
            st.info(
                "Rule-Based Fallback Recommendations — Gemini API Unavailable "
                "(Generated locally, NOT by Gemini)"
            )

        st.markdown(recommendations)


def render_evaluation_tab(state: dict[str, Any]) -> None:
    """Render model comparison metrics and prediction plots."""
    results: dict[str, Any] = state["results"]
    metrics: dict[str, dict[str, float]] = results["metrics"]

    st.subheader("Model Performance Comparison")
    metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
    metrics_df["Selected"] = metrics_df["Model"].apply(
        lambda m: "Yes (Best)" if m == results["best_model_name"] else "Comparison"
    )
    st.dataframe(
        metrics_df.style.format({"MAE": "{:.4f}", "MSE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        comp_path = OUTPUTS_DIR / "model_comparison.png"
        if comp_path.exists():
            st.image(str(comp_path), caption="Model Performance Comparison", width="stretch")
    with col2:
        avp_path = OUTPUTS_DIR / "actual_vs_predicted.png"
        if avp_path.exists():
            st.image(str(avp_path), caption="Actual vs Predicted Exam Scores", width="stretch")


def render_eda_tab(state: dict[str, Any]) -> None:
    """Render exploratory dataset insights, correlations, and charts."""
    df_raw: pd.DataFrame = state["df_raw"]
    df_clean: pd.DataFrame = state["df_clean"]

    st.subheader("Dataset Overview & Exploratory Analysis")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df_clean):,}")
    c2.metric("Total Columns", f"{df_clean.shape[1]}")
    c3.metric("Duplicates Removed", f"{int(df_raw.duplicated().sum())}")
    c4.metric("Mean Exam Score", f"{df_clean[TARGET_COLUMN].mean():.2f}")

    col1, col2 = st.columns(2)
    with col1:
        dist_path = OUTPUTS_DIR / "score_distribution.png"
        if dist_path.exists():
            st.image(str(dist_path), caption="Student Exam Score Distribution", width="stretch")
    with col2:
        hours_path = OUTPUTS_DIR / "study_hours_analysis.png"
        if hours_path.exists():
            st.image(str(hours_path), caption="Study Hours vs Exam Score", width="stretch")

    fi_path = OUTPUTS_DIR / "feature_importance.png"
    if fi_path.exists():
        st.image(
            str(fi_path),
            caption="Top 15 Feature Importances (Random Forest Regressor)",
            width="stretch",
        )

    with st.expander("Preview Cleaned Dataset (First 20 Rows)"):
        st.dataframe(df_clean.head(20), width="stretch")


def main() -> None:
    """Launch the Streamlit user interface."""
    st.title("🎓 Student Performance Prediction & AI Recommendation System")
    st.markdown(
        "Predict exam scores using trained Machine Learning models and receive personalized, "
        "actionable study guidance powered by **Google Gemini** (with deterministic fallback)."
    )

    try:
        state = load_pipeline_state()
    except Exception as exc:
        st.error(f"Failed to initialize application: {exc}")
        return

    render_sidebar(state)

    tab_predict, tab_eval, tab_eda = st.tabs(
        [
            "🎯 Predict & AI Advisor",
            "📊 Model Evaluation",
            "📈 Dataset Insights & Charts",
        ]
    )

    with tab_predict:
        render_prediction_tab(state)
    with tab_eval:
        render_evaluation_tab(state)
    with tab_eda:
        render_eda_tab(state)


if __name__ == "__main__":
    main()
