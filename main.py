"""Student Performance Prediction & AI-Based Improvement Recommendation System.

This module implements an end-to-end Machine Learning and Generative AI pipeline:
1. Loads and inspects the student performance dataset from `data/student_performance.csv`.
2. Performs exploratory data analysis (EDA) and data cleaning (duplicates, missing values).
3. Preprocesses numerical and categorical features without data leakage via scikit-learn
   ColumnTransformer and Pipeline objects fitted strictly on the training split.
4. Trains and evaluates Random Forest Regressor (primary) and Linear Regression
   (comparison) models using MAE, MSE, RMSE, and R² metrics.
5. Generates five high-resolution visualizations inside `outputs/`.
6. Provides an interactive student prediction interface with project-defined performance
   classification and personalized guidance via Google Gemini (with a clearly labelled
   rule-based fallback when Gemini is unavailable).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import matplotlib

# Use a non-interactive backend so chart generation works cleanly on Windows/VS Code/CLI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from google import genai

    GENAI_AVAILABLE = True
except ImportError:
    genai = None  # type: ignore[assignment]
    GENAI_AVAILABLE = False


# Reproducibility & path configuration
RANDOM_STATE = 42
TARGET_COLUMN = "Exam_Score"
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# Key interactive features prioritized for user entry (verified against dataset columns)
PRIMARY_INPUT_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Sleep_Hours",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Parental_Involvement",
    "Access_to_Resources",
]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the student performance dataset from CSV and validate its presence."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Please place 'student_performance.csv' inside the 'data/' folder."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset at '{csv_path}' is empty.")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    return df


def run_exploratory_data_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect dataset columns, data types, missing values, duplicates, and summary stats."""
    print("\n" + "=" * 72)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 72)

    duplicate_count = int(df.duplicated().sum())
    missing_series = df.isna().sum()
    missing_cols = missing_series[missing_series > 0]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"Dataset Shape       : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Target Column       : {TARGET_COLUMN}")
    print(f"Duplicate Records   : {duplicate_count}")
    print(f"Numerical Columns   : {len(numeric_cols)} -> {numeric_cols}")
    print(f"Categorical Columns : {len(categorical_cols)} -> {categorical_cols}")

    print("\nMissing Values Summary:")
    if missing_cols.empty:
        print("  No missing values found.")
    else:
        for col, cnt in missing_cols.items():
            pct = (cnt / len(df)) * 100
            print(f"  - {col}: {cnt} ({pct:.2f}%)")

    print("\nNumerical Summary Statistics:")
    print(df[numeric_cols].describe().round(2).to_string())

    correlations = (
        df[numeric_cols]
        .corr(numeric_only=True)[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values(ascending=False)
    )
    print(f"\nPearson Correlation with {TARGET_COLUMN}:")
    for col, corr_val in correlations.items():
        print(f"  - {col:20s}: {corr_val:+.4f}")

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_count": duplicate_count,
        "missing_counts": {str(k): int(v) for k, v in missing_cols.items()},
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "correlations": {str(k): float(v) for k, v in correlations.items()},
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate records and rows with missing target values."""
    cleaned = df.drop_duplicates().copy()
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    return cleaned


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Create a scikit-learn preprocessing pipeline for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def evaluate_regression_model(
    model_name: str,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute MAE, MSE, RMSE, and R² score on the held-out test set."""
    y_pred = pipeline.predict(x_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
    }
    print(
        f"  {model_name:24s} | MAE: {mae:.4f} | MSE: {mse:.4f} "
        f"| RMSE: {rmse:.4f} | R²: {r2:.4f}"
    )
    return metrics, y_pred


def train_and_evaluate_models(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Split data, train Random Forest and Linear Regression, and select the best model."""
    # Separate features and target strictly before splitting/preprocessing to avoid leakage
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    numeric_features = x.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = x.select_dtypes(exclude=[np.number]).columns.tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE
    )

    # Build separate preprocessing instances inside each model pipeline
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("regressor", LinearRegression()),
        ]
    )

    print("\n" + "=" * 72)
    print("MODEL TRAINING & EVALUATION (80/20 Train-Test Split, random_state=42)")
    print("=" * 72)
    print(f"Training samples : {len(x_train)}")
    print(f"Testing samples  : {len(x_test)}")
    print("Training Random Forest Regressor and Linear Regression...\n")

    rf_pipeline.fit(x_train, y_train)
    lr_pipeline.fit(x_train, y_train)

    models = {
        "Random Forest Regressor": rf_pipeline,
        "Linear Regression": lr_pipeline,
    }

    metrics_by_model: dict[str, dict[str, float]] = {}
    predictions_by_model: dict[str, np.ndarray] = {}

    for name, pipe in models.items():
        metrics, preds = evaluate_regression_model(name, pipe, x_test, y_test)
        metrics_by_model[name] = metrics
        predictions_by_model[name] = preds

    # Select better-performing model based on lowest RMSE (tie-break: highest R²)
    best_model_name = min(
        metrics_by_model,
        key=lambda m: (metrics_by_model[m]["RMSE"], -metrics_by_model[m]["R2"]),
    )
    best_pipeline = models[best_model_name]

    print(
        f"\nSelected Best Model: {best_model_name} "
        f"(RMSE = {metrics_by_model[best_model_name]['RMSE']:.4f}, "
        f"R² = {metrics_by_model[best_model_name]['R2']:.4f})"
    )

    # Extract feature defaults and valid metadata strictly from training split
    feature_defaults: dict[str, Any] = {}
    feature_metadata: dict[str, dict[str, Any]] = {}

    for col in x_train.columns:
        if col in numeric_features:
            col_series = x_train[col].dropna()
            median_val = float(col_series.median())
            feature_defaults[col] = median_val
            feature_metadata[col] = {
                "type": "numeric",
                "min": float(col_series.min()),
                "max": float(col_series.max()),
                "default": median_val,
            }
        else:
            col_series = x_train[col].dropna()
            mode_val = str(col_series.mode().iloc[0])
            options = sorted(col_series.astype(str).unique().tolist())
            feature_defaults[col] = mode_val
            feature_metadata[col] = {
                "type": "categorical",
                "options": options,
                "default": mode_val,
            }

    # Extract Random Forest feature importances for visualization and reporting
    rf_preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    rf_regressor: RandomForestRegressor = rf_pipeline.named_steps["regressor"]
    feature_names = rf_preprocessor.get_feature_names_out()
    clean_feature_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]
    importance_df = (
        pd.DataFrame(
            {
                "Feature": clean_feature_names,
                "Importance": rf_regressor.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": models,
        "metrics": metrics_by_model,
        "predictions": predictions_by_model,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "feature_defaults": feature_defaults,
        "feature_metadata": feature_metadata,
        "feature_importance": importance_df,
    }


def generate_visualizations(
    df: pd.DataFrame,
    results: dict[str, Any],
    outputs_dir: Path,
) -> list[Path]:
    """Generate and save five high-resolution analytical charts to `outputs/`."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Student Exam Score Distribution
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(df[TARGET_COLUMN], bins=25, kde=True, color="#2563EB", ax=ax)
    mean_score = float(df[TARGET_COLUMN].mean())
    median_score = float(df[TARGET_COLUMN].median())
    ax.axvline(
        mean_score, color="#DC2626", linestyle="--", linewidth=2,
        label=f"Mean: {mean_score:.2f}",
    )
    ax.axvline(
        median_score, color="#059669", linestyle="-.", linewidth=2,
        label=f"Median: {median_score:.2f}",
    )
    ax.set_title("Student Exam Score Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Exam Score", fontsize=11)
    ax.set_ylabel("Number of Students", fontsize=11)
    ax.legend(frameon=True)
    fig.tight_layout()
    path_dist = outputs_dir / "score_distribution.png"
    fig.savefig(path_dist, dpi=300)
    plt.close(fig)
    saved_paths.append(path_dist)

    # 2. Study Hours vs Exam Score
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.regplot(
        data=df,
        x="Hours_Studied",
        y=TARGET_COLUMN,
        scatter_kws={"alpha": 0.35, "s": 24, "color": "#1D4ED8"},
        line_kws={"color": "#DC2626", "linewidth": 2.2, "label": "Linear Trend"},
        ax=ax,
    )
    corr_hours = float(df["Hours_Studied"].corr(df[TARGET_COLUMN]))
    ax.set_title(
        f"Study Hours vs Exam Score (Pearson r = {corr_hours:.3f})",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Hours Studied (per week)", fontsize=11)
    ax.set_ylabel("Exam Score", fontsize=11)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    path_hours = outputs_dir / "study_hours_analysis.png"
    fig.savefig(path_hours, dpi=300)
    plt.close(fig)
    saved_paths.append(path_hours)

    # 3. Actual vs Predicted Exam Scores (both models side by side)
    y_test = results["y_test"]
    preds = results["predictions"]
    metrics = results["metrics"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    model_order = ["Linear Regression", "Random Forest Regressor"]
    colors = {"Linear Regression": "#0D9488", "Random Forest Regressor": "#2563EB"}

    min_val = float(min(y_test.min(), min(p.min() for p in preds.values()))) - 1
    max_val = float(max(y_test.max(), max(p.max() for p in preds.values()))) + 1

    for ax, model_name in zip(axes, model_order):
        y_pred = preds[model_name]
        r2_val = metrics[model_name]["R2"]
        rmse_val = metrics[model_name]["RMSE"]
        ax.scatter(
            y_test,
            y_pred,
            alpha=0.4,
            s=22,
            color=colors[model_name],
            label="Test Samples",
        )
        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            color="#DC2626",
            linestyle="--",
            linewidth=2,
            label="Ideal Prediction (y = x)",
        )
        ax.set_title(
            f"{model_name}\n(RMSE = {rmse_val:.3f}, R² = {r2_val:.3f})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Actual Exam Score", fontsize=11)
        ax.set_ylabel("Predicted Exam Score", fontsize=11)
        ax.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Actual vs Predicted Exam Scores on Test Set",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    path_actual_pred = outputs_dir / "actual_vs_predicted.png"
    fig.savefig(path_actual_pred, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path_actual_pred)

    # 4. Feature Importance (Top 15 from Random Forest Regressor)
    top_n = results["feature_importance"].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh(top_n["Feature"], top_n["Importance"], color="#2563EB")
    ax.set_title(
        "Top 15 Feature Importances (Random Forest Regressor)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Relative Importance", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, float(top_n["Importance"].max()) * 1.15)
    fig.tight_layout()
    path_fi = outputs_dir / "feature_importance.png"
    fig.savefig(path_fi, dpi=300)
    plt.close(fig)
    saved_paths.append(path_fi)

    # 5. Model Performance Comparison (MAE, RMSE, R²)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    model_names = list(metrics.keys())
    x_pos = np.arange(len(model_names))
    bar_width = 0.35

    mae_vals = [metrics[m]["MAE"] for m in model_names]
    rmse_vals = [metrics[m]["RMSE"] for m in model_names]
    r2_vals = [metrics[m]["R2"] for m in model_names]

    bars_mae = axes[0].bar(x_pos - bar_width / 2, mae_vals, bar_width, label="MAE", color="#3B82F6")
    bars_rmse = axes[0].bar(x_pos + bar_width / 2, rmse_vals, bar_width, label="RMSE", color="#F59E0B")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(model_names, fontsize=10)
    axes[0].set_ylabel("Error (Lower is Better)", fontsize=11)
    axes[0].set_title("Error Metrics Comparison (MAE & RMSE)", fontsize=12, fontweight="bold")
    axes[0].legend(frameon=True)
    axes[0].set_ylim(0, max(rmse_vals) * 1.22)

    for bar in list(bars_mae) + list(bars_rmse):
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.05,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    bars_r2 = axes[1].bar(
        x_pos, r2_vals, width=0.45, color=["#2563EB", "#0D9488"]
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(model_names, fontsize=10)
    axes[1].set_ylabel("R² Score (Higher is Better)", fontsize=11)
    axes[1].set_title("Coefficient of Determination (R² Score)", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0, 1.05)

    for bar in bars_r2:
        height = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.02,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )

    fig.suptitle(
        "Model Performance Comparison: Random Forest vs Linear Regression",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    path_comp = outputs_dir / "model_comparison.png"
    fig.savefig(path_comp, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path_comp)

    return saved_paths


def classify_performance(predicted_score: float) -> str:
    """Classify predicted exam score using project-defined thresholds.

    Note: These thresholds are project-defined categories calibrated to this
    dataset's exam score distribution (mean ~67.2, IQR 65-69), not official
    academic grading standards.
    """
    if predicted_score >= 75.0:
        return "Excellent"
    if predicted_score >= 70.0:
        return "Good"
    if predicted_score >= 65.0:
        return "Average"
    return "Needs Improvement"


def generate_fallback_recommendations(
    student_data: dict[str, Any],
    predicted_score: float,
    category: str,
) -> str:
    """Generate clearly labelled rule-based recommendations when Gemini is unavailable."""
    hours = float(student_data.get("Hours_Studied", 20))
    attendance = float(student_data.get("Attendance", 80))
    prev_scores = float(student_data.get("Previous_Scores", 75))
    sleep = float(student_data.get("Sleep_Hours", 7))
    tutoring = float(student_data.get("Tutoring_Sessions", 1))
    activity = float(student_data.get("Physical_Activity", 3))
    parental = str(student_data.get("Parental_Involvement", "Medium"))
    resources = str(student_data.get("Access_to_Resources", "Medium"))

    lines = [
        "[Rule-Based Fallback Recommendations - Gemini API Unavailable]",
        "Note: Generated locally using deterministic rules (NOT generated by Gemini).",
        f"Predicted Score: {predicted_score:.2f} | Project Category: {category}",
        "",
        "1. Personalized Study Recommendations:",
    ]

    if hours < 15:
        lines.append(
            f"   - Your weekly study time ({hours:.0f} hrs) is below the dataset average (~20 hrs). "
            "Aim to add 4-6 structured study hours per week."
        )
    elif hours < 25:
        lines.append(
            f"   - Your study time ({hours:.0f} hrs/week) is solid. Focus on active recall and "
            "timed practice tests to boost efficiency."
        )
    else:
        lines.append(
            f"   - You already dedicate strong study time ({hours:.0f} hrs/week). Prioritize "
            "high-yield revision and weak-topic consolidation."
        )

    lines.append("2. Study Habits & Preparation:")
    if prev_scores < 70:
        lines.append(
            f"   - With previous scores at {prev_scores:.0f}, break subjects into smaller modules, "
            "review foundational concepts, and solve past paper questions weekly."
        )
    else:
        lines.append(
            f"   - Build on your previous score ({prev_scores:.0f}) using spaced repetition and "
            "error-log reviews after practice quizzes."
        )

    if tutoring == 0 and category in {"Average", "Needs Improvement"}:
        lines.append(
            "   - Consider 1-2 targeted tutoring or peer-study sessions per week for challenging subjects."
        )

    lines.append("3. Attendance Advice:")
    if attendance < 80:
        lines.append(
            f"   - Attendance ({attendance:.0f}%) is a major driver in the model. Raising attendance "
            "toward 90%+ can meaningfully support classroom comprehension."
        )
    else:
        lines.append(
            f"   - Maintain your strong attendance ({attendance:.0f}%) and review class notes within "
            "24 hours of each lecture."
        )

    lines.append("4. Time Management & Well-Being:")
    if sleep < 7:
        lines.append(
            f"   - Sleep ({sleep:.0f} hrs/night) is slightly low; target 7-8 hours for better memory retention."
        )
    else:
        lines.append(
            f"   - Keep your healthy sleep routine ({sleep:.0f} hrs/night) and use 45-50 minute focused "
            "study blocks with short breaks."
        )

    if activity < 2:
        lines.append(
            "   - Add light physical activity (2-3 sessions/week) to reduce stress and sharpen concentration."
        )

    lines.append("5. Support & Resources:")
    if resources == "Low":
        lines.append(
            "   - Leverage free library textbooks, open educational videos, and teacher office hours to "
            "bridge resource gaps."
        )
    if parental == "Low":
        lines.append(
            "   - Share your weekly study goals with a mentor, teacher, or family member for regular accountability."
        )
    if resources != "Low" and parental != "Low":
        lines.append(
            "   - Continue utilizing available study materials and supportive check-ins to stay on track."
        )

    lines.append("6. Motivational Guidance:")
    lines.append(
        "   - Consistency matters more than cramming. Small, measurable improvements in attendance, "
        "focused practice, and rest compound steadily over the term."
    )
    lines.append(
        "   - Disclaimer: Predictions are statistical estimates from historical patterns and do not "
        "guarantee exact future exam marks."
    )

    return "\n".join(lines)


def generate_gemini_recommendations(
    student_data: dict[str, Any],
    predicted_score: float,
    category: str,
) -> tuple[str, str]:
    """Generate personalized academic guidance using Google Gemini API with fallback.

    Returns:
        Tuple of (recommendation_text, source_label) where source_label is
        either "gemini" or "fallback".
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not GENAI_AVAILABLE or genai is None:
        return generate_fallback_recommendations(student_data, predicted_score, category), "fallback"

    feature_summary = "\n".join(f"- {key}: {val}" for key, val in student_data.items())
    prompt = f"""You are a helpful, ethical academic advisor AI.
A machine learning regression model analyzed a student's academic profile and produced an estimated score.

Student Profile Features:
{feature_summary}

ML Model Output:
- Predicted Exam Score: {predicted_score:.2f}
- Project-Defined Performance Category: {category}
(Note: Performance categories are project-defined thresholds calibrated to this dataset, not official academic standards.)

Please provide practical, encouraging, well-structured guidance covering all six sections below:
1. Personalized study recommendations
2. Suggestions to improve study habits
3. Attendance improvement advice
4. Time management suggestions
5. Subject preparation recommendations
6. Positive and practical motivational guidance

Important rules:
- Base your advice strictly on the student's provided profile and ML estimate.
- Do NOT claim to know the student's actual final marks or guarantee future exam results.
- Keep the tone supportive, concise, and actionable for a student.
"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )
        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Empty response received from Gemini API.")

        formatted = (
            f"[AI Recommendations - Powered by Google Gemini ({GEMINI_MODEL_NAME})]\n"
            f"Note: Based on ML estimate ({predicted_score:.2f} / {category}); "
            "does not guarantee actual exam results.\n\n"
            f"{text}"
        )
        return formatted, "gemini"
    except Exception as exc:
        print(f"\n[Warning] Gemini API request failed ({exc}). Switching to fallback.")
        return generate_fallback_recommendations(student_data, predicted_score, category), "fallback"


def predict_student_performance(
    student_data: dict[str, Any],
    best_pipeline: Pipeline,
) -> tuple[float, str]:
    """Predict exam score and project-defined performance category for a single student."""
    input_df = pd.DataFrame([student_data])
    predicted_score = float(best_pipeline.predict(input_df)[0])
    category = classify_performance(predicted_score)
    return predicted_score, category


def prompt_feature_value(feature_name: str, meta: dict[str, Any]) -> Any:
    """Prompt the user for a single feature with input validation and default support."""
    default_val = meta["default"]

    if meta["type"] == "numeric":
        min_v, max_v = meta["min"], meta["max"]
        prompt_text = (
            f"  {feature_name} (range {min_v:g}-{max_v:g}, Enter for default {default_val:g}): "
        )
        while True:
            raw = input(prompt_text).strip()
            if raw.lower() == "q":
                return None
            if raw == "":
                return default_val
            try:
                val = float(raw)
                if min_v <= val <= max_v:
                    return val
                print(f"    Please enter a value between {min_v:g} and {max_v:g}.")
            except ValueError:
                print("    Invalid number. Please try again (or press Enter for default).")
    else:
        options: list[str] = meta["options"]
        options_map = {opt.lower(): opt for opt in options}
        options_str = "/".join(options)
        prompt_text = (
            f"  {feature_name} ({options_str}, Enter for default '{default_val}'): "
        )
        while True:
            raw = input(prompt_text).strip()
            if raw.lower() == "q":
                return None
            if raw == "":
                return default_val
            if raw.lower() in options_map:
                return options_map[raw.lower()]
            print(f"    Invalid option. Choose one of: {options_str}.")


def run_interactive_prediction(results: dict[str, Any]) -> None:
    """Run an interactive CLI loop allowing users to predict scores and get AI guidance."""
    best_pipeline: Pipeline = results["best_pipeline"]
    best_model_name: str = results["best_model_name"]
    defaults: dict[str, Any] = results["feature_defaults"]
    metadata: dict[str, dict[str, Any]] = results["feature_metadata"]

    available_primary = [f for f in PRIMARY_INPUT_FEATURES if f in metadata]
    other_features = [f for f in metadata if f not in available_primary]

    print("\n" + "=" * 72)
    print("INTERACTIVE STUDENT PERFORMANCE PREDICTION & AI ADVISOR")
    print("=" * 72)
    print(f"Active Prediction Model : {best_model_name}")
    print(
        "Performance Thresholds  : Excellent (>=75), Good (70-74.99), "
        "Average (65-69.99), Needs Improvement (<65)"
    )
    print("                          [Project-defined thresholds, not official academic standards]")
    print("Tip: Press Enter at any prompt to use the dataset default, or type 'q' to quit.\n")

    while True:
        student_data = dict(defaults)
        print("Enter student details:")
        cancelled = False

        for feat in available_primary:
            val = prompt_feature_value(feat, metadata[feat])
            if val is None:
                cancelled = True
                break
            student_data[feat] = val

        if cancelled:
            print("Exiting prediction interface.")
            break

        if other_features:
            customize = (
                input(
                    f"\nCustomize remaining {len(other_features)} background features? "
                    "(y/N, Enter uses dataset defaults): "
                )
                .strip()
                .lower()
            )
            if customize == "y":
                for feat in other_features:
                    val = prompt_feature_value(feat, metadata[feat])
                    if val is None:
                        cancelled = True
                        break
                    student_data[feat] = val

        if cancelled:
            print("Exiting prediction interface.")
            break

        predicted_score, category = predict_student_performance(student_data, best_pipeline)
        recommendations, source = generate_gemini_recommendations(
            student_data, predicted_score, category
        )

        print("\n" + "-" * 72)
        print("PREDICTION RESULT")
        print("-" * 72)
        print(f"Predicted Exam Score : {predicted_score:.2f}")
        print(
            f"Performance Category : {category} "
            "(Project-defined threshold; not an official academic standard)"
        )
        print(f"Recommendation Mode  : {'Google Gemini AI' if source == 'gemini' else 'Rule-Based Fallback'}")
        print("-" * 72)
        print(recommendations)
        print("-" * 72)

        again = input("\nPredict for another student? (y/N): ").strip().lower()
        if again != "y":
            print("Session finished. Thank you!")
            break


def run_demo_prediction(results: dict[str, Any]) -> None:
    """Execute a sample prediction to verify the ML + GenAI/fallback recommendation pipeline."""
    sample_student = dict(results["feature_defaults"])
    sample_student.update(
        {
            "Hours_Studied": 26.0,
            "Attendance": 90.0,
            "Previous_Scores": 82.0,
            "Sleep_Hours": 7.0,
            "Tutoring_Sessions": 2.0,
            "Physical_Activity": 3.0,
            "Parental_Involvement": "High",
            "Access_to_Resources": "High",
        }
    )

    predicted_score, category = predict_student_performance(
        sample_student, results["best_pipeline"]
    )
    recommendations, source = generate_gemini_recommendations(
        sample_student, predicted_score, category
    )

    print("\n" + "=" * 72)
    print("SAMPLE STUDENT PREDICTION DEMO")
    print("=" * 72)
    print("Sample Input (Key Features):")
    for feat in PRIMARY_INPUT_FEATURES:
        if feat in sample_student:
            print(f"  - {feat:22s}: {sample_student[feat]}")
    print(f"\nPredicted Exam Score : {predicted_score:.2f}")
    print(
        f"Performance Category : {category} "
        "(Project-defined threshold; not an official academic standard)"
    )
    print(f"Recommendation Mode  : {'Google Gemini AI' if source == 'gemini' else 'Rule-Based Fallback'}")
    print("-" * 72)
    print(recommendations)
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    """Parse command-line flags for interactive, demo, or batch execution."""
    parser = argparse.ArgumentParser(
        description="Student Performance Prediction & AI-Based Improvement Recommendation System"
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Train models and generate charts without launching the interactive prompt.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a sample student prediction and recommendation test after training.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the complete ML training, evaluation, visualization, and prediction workflow."""
    args = parse_args()

    print("=" * 72)
    print("STUDENT PERFORMANCE PREDICTION & AI-BASED IMPROVEMENT SYSTEM")
    print("=" * 72)

    df_raw = load_dataset(DATA_PATH)
    run_exploratory_data_analysis(df_raw)

    df_clean = clean_dataset(df_raw)
    results = train_and_evaluate_models(df_clean)

    saved_charts = generate_visualizations(df_clean, results, OUTPUTS_DIR)
    print("\nGenerated Visualizations:")
    for chart_path in saved_charts:
        print(f"  - {chart_path}")

    if args.demo:
        run_demo_prediction(results)

    if not args.no_interactive:
        run_interactive_prediction(results)


if __name__ == "__main__":
    main()
