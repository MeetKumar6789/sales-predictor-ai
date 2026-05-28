
# =============================================================================
# SALES PREDICTION PROJECT - Advertising Dataset
# Features: TV, Radio, Newspaper -> Target: Sales
# Models  : Linear Regression | Ridge | Lasso
# Author  : Data Science Pipeline
# =============================================================================

# -- Cell 1: Import Libraries -------------------------------------------------
"""
Cell 1 - Import all required libraries.
"""

import sys
import io
# Force UTF-8 output on all platforms (fixes Windows cp1252 emoji issues)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (no GUI pop-ups)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# -- Aesthetic configuration --------------------------------------------------
sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "#F8F9FA",
})

RANDOM_STATE = 42
print("[OK] Libraries imported successfully.")


# -- Cell 2: Data Loading & Exploration ---------------------------------------
"""
Cell 2 - Load the Advertising dataset and explore its structure.

The dataset is fetched directly from a reliable public URL so the script
works out of the box. If you already have a local CSV, replace the URL
with the file path (e.g., pd.read_csv('Advertising.csv')).
"""

DATA_URL = (
    "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"
)

print("=" * 60)
print("        SALES PREDICTION - DATA LOADING & EXPLORATION")
print("=" * 60)

# -- Load data ----------------------------------------------------------------
df = pd.read_csv(DATA_URL, index_col=0)

# Rename columns to clean title-case labels (defensive - dataset varies)
df.columns = [c.strip().title() for c in df.columns]

print(f"\n[DATA]  Dataset loaded from: {DATA_URL}")
print(f"\n[SHAPE] {df.shape[0]} rows x {df.shape[1]} columns")

# -- Basic info ---------------------------------------------------------------
print("\n-- DataFrame Info --------------------------------------------------")
df.info()

# -- Descriptive statistics ---------------------------------------------------
print("\n-- Descriptive Statistics ------------------------------------------")
print(df.describe().round(3).to_string())

# -- Null-value audit ---------------------------------------------------------
print("\n-- Null Value Check ------------------------------------------------")
null_counts = df.isnull().sum()
null_pct    = (null_counts / len(df) * 100).round(2)
null_audit  = pd.DataFrame({"Missing Count": null_counts, "Missing %": null_pct})
print(null_audit.to_string())

if null_counts.sum() == 0:
    print("\n[OK] No missing values found.")
else:
    print(f"\n[WARN] {null_counts.sum()} missing value(s) detected - will be handled in preprocessing.")

print("\n-- First 5 rows ----------------------------------------------------")
print(df.head().to_string())


# -- Cell 3: Exploratory Data Analysis (EDA) ----------------------------------
"""
Cell 3 - Visual exploration:
  * Correlation heatmap
  * Pairplot
  * Individual scatter plots (TV / Radio / Newspaper vs Sales)
"""

print("\n" + "=" * 60)
print("           EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

FEATURES = ["Tv", "Radio", "Newspaper"]    # column names after title-casing
TARGET   = "Sales"

# Guard: accept either 'TV'/'Tv'/'tv' spelling
actual_cols = {c.lower(): c for c in df.columns}
FEATURES = [actual_cols.get(f.lower(), f) for f in FEATURES]
TARGET   = actual_cols.get(TARGET.lower(), TARGET)

# -- 3a: Correlation Heatmap --------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4.5))
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))     # hide upper triangle
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
    linewidths=0.6, square=True, ax=ax,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Feature Correlation Heatmap", fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig("correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("[SAVED] correlation_heatmap.png")

# -- 3b: Pairplot -------------------------------------------------------------
pairplot_fig = sns.pairplot(
    df, diag_kind="kde", plot_kws={"alpha": 0.55, "edgecolor": "none"},
    diag_kws={"fill": True},
)
pairplot_fig.figure.suptitle(
    "Pairplot - Advertising Features vs Sales", y=1.02, fontweight="bold"
)
pairplot_fig.savefig("pairplot.png", bbox_inches="tight")
plt.close()
print("[SAVED] pairplot.png")

# -- 3c: Individual Scatter Plots ---------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
colors = ["#4A90D9", "#E8773D", "#5BAD6F"]
labels = ["TV Budget ($K)", "Radio Budget ($K)", "Newspaper Budget ($K)"]

for ax, feat, color, label in zip(axes, FEATURES, colors, labels):
    ax.scatter(df[feat], df[TARGET], alpha=0.6, color=color,
               edgecolors="white", linewidths=0.4, s=60)

    # Trend line
    z = np.polyfit(df[feat], df[TARGET], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[feat].min(), df[feat].max(), 200)
    ax.plot(x_line, p(x_line), color="crimson", linewidth=1.8,
            linestyle="--", label="Trend")

    ax.set_xlabel(label, fontweight="bold")
    ax.set_ylabel("Sales ($K)", fontweight="bold")
    ax.set_title(f"{label.split()[0]} vs Sales", fontweight="bold")
    ax.legend(fontsize=9)

fig.suptitle("Advertising Budget vs Sales", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("scatter_plots.png", bbox_inches="tight")
plt.close()
print("[SAVED] scatter_plots.png")


# -- Cell 4: Preprocessing ----------------------------------------------------
"""
Cell 4 - Handle missing values, feature selection, train-test split (80/20),
and optional feature scaling for Ridge / Lasso regularisation models.
"""

print("\n" + "=" * 60)
print("                  DATA PREPROCESSING")
print("=" * 60)

# -- 4a: Handle missing values (if any) ---------------------------------------
if df.isnull().sum().sum() > 0:
    df.fillna(df.median(numeric_only=True), inplace=True)
    print("[FIX] Missing values imputed with column medians.")
else:
    print("[OK] No missing values - no imputation needed.")

# -- 4b: Feature / Target selection -------------------------------------------
X = df[FEATURES].values
y = df[TARGET].values
print(f"\n[OK] Features : {FEATURES}")
print(f"[OK] Target   : {TARGET}")
print(f"[OK] X shape  : {X.shape} | y shape: {y.shape}")

# -- 4c: Train-Test Split (80 / 20) -------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)
print(f"\n[OK] Train set : {X_train.shape[0]} samples")
print(f"[OK] Test  set : {X_test.shape[0]} samples")

# -- 4d: Feature Scaling (for Ridge & Lasso) ----------------------------------
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("\n[OK] Features scaled with StandardScaler (used for Ridge & Lasso).")


# -- Cell 5: Model Training ---------------------------------------------------
"""
Cell 5 - Train three regression models:
  1. Linear Regression  (no regularisation)
  2. Ridge Regression   (L2 regularisation)
  3. Lasso Regression   (L1 regularisation)
"""

print("\n" + "=" * 60)
print("                   MODEL TRAINING")
print("=" * 60)

# -- Instantiate models -------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression" : Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Lasso Regression" : Lasso(alpha=0.1, random_state=RANDOM_STATE, max_iter=10_000),
}

trained_models = {}
predictions    = {}

for name, model in models.items():
    # Ridge & Lasso benefit from scaled features; Linear Regression is flexible
    X_tr = X_train_sc if name != "Linear Regression" else X_train
    X_te = X_test_sc  if name != "Linear Regression" else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)

    trained_models[name] = (model, X_te)
    predictions[name]    = y_pred
    print(f"[OK] {name} trained successfully.")

print("\n[DONE] All models trained.")


# -- Cell 6: Model Evaluation -------------------------------------------------
"""
Cell 6 - Evaluate each model using MAE, RMSE, and R^2 score.
         Display results in a formatted summary table.
"""

print("\n" + "=" * 60)
print("                  MODEL EVALUATION")
print("=" * 60)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute regression evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth target values.
    y_pred : np.ndarray
        Predicted target values.

    Returns
    -------
    dict
        Dictionary with MAE, RMSE, and R2 keys.
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}


results = {}
for name, y_pred in predictions.items():
    results[name] = evaluate_model(y_test, y_pred)

results_df = pd.DataFrame(results).T
results_df.index.name = "Model"
results_df = results_df.sort_values("R2", ascending=False)

print("\n-- Evaluation Summary (sorted by R2) -------------------------------")
print(results_df.to_string())

# Identify best model by R2
best_model_name = results_df["R2"].idxmax()
best_r2         = results_df.loc[best_model_name, "R2"]
print(f"\n[BEST] Model : {best_model_name}  (R2 = {best_r2})")


# -- Cell 7: Visualisation ----------------------------------------------------
"""
Cell 7 - Visual evaluation:
  * Actual vs Predicted scatter plot for all three models
  * Residual plot for all three models
"""

print("\n" + "=" * 60)
print("           EVALUATION VISUALISATIONS")
print("=" * 60)

model_colors = {
    "Linear Regression": "#4A90D9",
    "Ridge Regression" : "#E8773D",
    "Lasso Regression" : "#5BAD6F",
}

# -- 7a: Actual vs Predicted --------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, y_pred) in zip(axes, predictions.items()):
    color = model_colors[name]
    ax.scatter(y_test, y_pred, alpha=0.75, color=color,
               edgecolors="white", linewidths=0.4, s=65, label="Predictions")

    # Perfect-prediction reference line
    lims = [min(y_test.min(), y_pred.min()) - 0.5,
            max(y_test.max(), y_pred.max()) + 0.5]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal")

    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual Sales ($K)", fontweight="bold")
    ax.set_ylabel("Predicted Sales ($K)", fontweight="bold")
    ax.set_title(name, fontweight="bold")
    ax.legend(fontsize=8)

    # Annotate R2
    ax.text(0.05, 0.93,
            f"R2 = {results[name]['R2']}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.3"))

fig.suptitle("Actual vs Predicted Sales - All Models",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("[SAVED] actual_vs_predicted.png")

# -- 7b: Residual Plots -------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, y_pred) in zip(axes, predictions.items()):
    color     = model_colors[name]
    residuals = y_test - y_pred

    ax.scatter(y_pred, residuals, alpha=0.7, color=color,
               edgecolors="white", linewidths=0.4, s=65)
    ax.axhline(0, color="crimson", linestyle="--", linewidth=1.5)

    ax.set_xlabel("Predicted Sales ($K)", fontweight="bold")
    ax.set_ylabel("Residuals",            fontweight="bold")
    ax.set_title(f"Residuals - {name}",   fontweight="bold")

fig.suptitle("Residual Plots - All Models",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("residual_plots.png", bbox_inches="tight")
plt.close()
print("[SAVED] residual_plots.png")

# -- 7c: Model Comparison Bar Chart -------------------------------------------
metrics_to_plot = ["MAE", "RMSE", "R2"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

for ax, metric in zip(axes, metrics_to_plot):
    values     = results_df[metric]
    bar_colors = [model_colors.get(m, "#888") for m in values.index]
    bars = ax.bar(values.index, values, color=bar_colors, edgecolor="white",
                  linewidth=0.8, width=0.5)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.005 if metric != "R2" else 0.003),
            f"{val:.4f}", ha="center", va="bottom", fontsize=9
        )

    ax.set_title(metric, fontweight="bold")
    ax.set_xticks(range(len(values.index)))
    ax.set_xticklabels(
        [n.replace(" Regression", "\nRegression") for n in values.index],
        fontsize=9
    )
    ax.set_ylabel(metric)

fig.suptitle("Model Performance Comparison",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("model_comparison.png", bbox_inches="tight")
plt.close()
print("[SAVED] model_comparison.png")


# -- Cell 8: Save Best Model --------------------------------------------------
"""
Cell 8 - Persist the best-performing model (and scaler, if applicable)
         to disk using joblib for future inference.
"""

print("\n" + "=" * 60)
print("                   SAVING BEST MODEL")
print("=" * 60)

MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

best_model_obj = trained_models[best_model_name][0]

# Persist model
model_path = os.path.join(MODEL_DIR, "best_model.pkl")
joblib.dump(best_model_obj, model_path)
print(f"[SAVED] Best model ({best_model_name}) -> {model_path}")

# Persist scaler (needed for Ridge/Lasso inference)
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
joblib.dump(scaler, scaler_path)
print(f"[SAVED] StandardScaler               -> {scaler_path}")

# Persist metadata
metadata = {
    "best_model"   : best_model_name,
    "features"     : FEATURES,
    "target"       : TARGET,
    "r2_score"     : best_r2,
    "random_state" : RANDOM_STATE,
    "train_samples": X_train.shape[0],
    "test_samples" : X_test.shape[0],
}
meta_path = os.path.join(MODEL_DIR, "metadata.pkl")
joblib.dump(metadata, meta_path)
print(f"[SAVED] Metadata                      -> {meta_path}")


# -- Cell 9: Inference Demo ---------------------------------------------------
"""
Cell 9 - Load the saved model and make a sample prediction to verify the
         end-to-end pipeline.
"""

print("\n" + "=" * 60)
print("          INFERENCE DEMO (Load & Predict)")
print("=" * 60)

# Reload artifacts
loaded_model  = joblib.load(model_path)
loaded_scaler = joblib.load(scaler_path)
loaded_meta   = joblib.load(meta_path)

print(f"\n[LOAD] Model    : {loaded_meta['best_model']}")
print(f"[LOAD] Features : {loaded_meta['features']}")

# Sample input (TV=150, Radio=30, Newspaper=40)
sample_input = np.array([[150, 30, 40]])         # shape (1, 3)

# Scale only if the best model is Ridge or Lasso
if loaded_meta["best_model"] != "Linear Regression":
    sample_input = loaded_scaler.transform(sample_input)

predicted_sales = loaded_model.predict(sample_input)[0]

print(f"\n[INPUT]  TV=$150K | Radio=$30K | Newspaper=$40K")
print(f"[PRED]   Predicted Sales -> ${predicted_sales:.2f}K")

print("\n" + "=" * 60)
print("[DONE] Sales Prediction Pipeline Completed Successfully!")
print("=" * 60)
