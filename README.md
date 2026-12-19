# Student Performance Prediction & AI-Based Improvement Recommendation System

An end-to-end **Machine Learning + Generative AI** project that predicts student exam scores using `scikit-learn`, compares **Linear Regression** and **Random Forest Regressor**, generates analytical visualizations, and delivers personalized study recommendations via **Google Gemini** (`google-genai`) with a deterministic rule-based fallback.

![Streamlit Dashboard UI](outputs/ui_dashboard.png)

## Features

- **Leakage-Free ML Pipeline:** Median/mode imputation, `StandardScaler`, and `OneHotEncoder` wrapped inside `scikit-learn` `ColumnTransformer` + `Pipeline` fitted strictly on the 80% training split (`random_state=42`).
- **Model Comparison:** Trains and evaluates **Linear Regression** (`MAE = 0.4524`, `RMSE = 1.8044`, `R² = 0.7696`) and **Random Forest Regressor** (`MAE = 1.0730`, `RMSE = 2.1495`, `R² = 0.6731`), automatically selecting the better model.
- **Interactive Streamlit Web UI (`app.py`):** 3-tab dashboard (**Predict & AI Advisor**, **Model Evaluation**, **Dataset Insights & Charts**).
- **Interactive CLI (`main.py`):** Single-file terminal pipeline for training, plotting, and predicting.
- **Generative AI Advisor:** Uses `GEMINI_API_KEY` environment variable with Google's `google-genai` SDK (`gemini-2.5-flash`), plus a clearly labelled offline rule-based fallback.
- **Executive Report:** Available in both [REPORT.md](REPORT.md) and [REPORT.pdf](REPORT.pdf).

## Project Structure

```text
Student-Performance-AI/
├── data/
│   └── student_performance.csv
├── outputs/
│   ├── score_distribution.png
│   ├── study_hours_analysis.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── ui_dashboard.png
│   └── ui_prediction_output.png
├── app.py              # Streamlit Web Dashboard UI
├── main.py             # Core ML + GenAI + Visualization Pipeline
├── requirements.txt    # Python dependencies
├── REPORT.md           # Concise Markdown Report with Tables & Charts
├── REPORT.pdf          # Printable Executive PDF Report
└── .gitignore          # GitHub-ready ignore rules
```

## Quick Start (VS Code / Windows PowerShell)

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. *(Optional)* **Configure Google Gemini API Key:**
   ```powershell
   $env:GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
3. **Run the Streamlit Web Dashboard:**
   ```powershell
   streamlit run app.py
   ```
4. **Or run the CLI Pipeline:**
   ```powershell
   python main.py
   ```

> **Note:** Performance categories (`Excellent >= 75`, `Good 70–74.99`, `Average 65–69.99`, `Needs Improvement < 65`) are project-defined thresholds calibrated to this dataset, not official academic standards.
