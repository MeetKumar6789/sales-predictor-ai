
# =============================================================================
# SALES PREDICTION — ENHANCED ACCURACY VERSION
# Features: TV, Radio, Newspaper + Polynomial/Interaction Features
# Models  : Linear | Ridge | Lasso | ElasticNet | Random Forest |
#           Gradient Boosting | SVR | Stacking Ensemble
# Techniques: PolynomialFeatures, GridSearchCV, KFold CV, Ensemble Stacking
# =============================================================================

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os

# -- sklearn ------------------------------------------------------------------
from sklearn.linear_model       import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble           import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm                import SVR
from sklearn.ensemble           import StackingRegressor
from sklearn.preprocessing      import StandardScaler, PolynomialFeatures
from sklearn.pipeline           import Pipeline
from sklearn.model_selection    import (train_test_split, KFold,
                                        cross_val_score, GridSearchCV)
from sklearn.metrics            import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 120, "axes.titlesize": 13,
                      "axes.labelsize": 11, "figure.facecolor": "#F8F9FA"})
RANDOM_STATE = 42
print("[OK] Libraries imported.")


# =============================================================================
# CELL 1 — Load Data
# =============================================================================
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"
df = pd.read_csv(DATA_URL, index_col=0)
df.columns = [c.strip().title() for c in df.columns]

actual_cols = {c.lower(): c for c in df.columns}
FEATURES    = [actual_cols.get(f, f) for f in ["tv", "radio", "newspaper"]]
TARGET      = actual_cols.get("sales", "Sales")

print(f"[DATA]  {df.shape[0]} rows x {df.shape[1]} cols | Features: {FEATURES} -> {TARGET}")
print(df.describe().round(2).to_string())


# =============================================================================
# CELL 2 — Feature Engineering
#
# KEY INSIGHT: TV*Radio interaction is highly non-linear.
# Adding polynomial + interaction terms dramatically boosts accuracy.
# =============================================================================
print("\n" + "=" * 60)
print("           FEATURE ENGINEERING")
print("=" * 60)

X_raw = df[FEATURES].values
y     = df[TARGET].values

# -- Polynomial features (degree=2) creates: TV^2, Radio^2, Newspaper^2,
#    TV*Radio, TV*Newspaper, Radio*Newspaper  (9 features total from 3)
poly        = PolynomialFeatures(degree=2, include_bias=False)
X_poly      = poly.fit_transform(X_raw)
feat_names  = poly.get_feature_names_out(FEATURES)

print(f"[FE] Original features   : {X_raw.shape[1]}")
print(f"[FE] Polynomial features : {X_poly.shape[1]}")
print(f"[FE] Feature names       : {list(feat_names)}")

# -- Correlation of new features with Sales -----------------------------------
poly_df = pd.DataFrame(X_poly, columns=feat_names)
poly_df[TARGET] = y
corr_with_sales = poly_df.corr()[TARGET].drop(TARGET).sort_values(ascending=False)
print("\n[FE] Correlation of all features with Sales:")
print(corr_with_sales.round(4).to_string())

# -- Plot feature correlations ------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
colors  = ["#4A90D9" if v > 0 else "#E8773D" for v in corr_with_sales]
ax.barh(corr_with_sales.index, corr_with_sales.values, color=colors, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlations with Sales (incl. Polynomial)", fontweight="bold")
ax.set_xlabel("Pearson Correlation")
plt.tight_layout()
plt.savefig("feature_correlations.png", bbox_inches="tight")
plt.close()
print("[SAVED] feature_correlations.png")


# =============================================================================
# CELL 3 — Train / Test Split
# =============================================================================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=RANDOM_STATE
)
X_train_poly, X_test_poly, _, _ = train_test_split(
    X_poly, y, test_size=0.20, random_state=RANDOM_STATE
)

# Scaler fitted on training poly features only (prevent leakage)
scaler_poly = StandardScaler()
X_train_sc  = scaler_poly.fit_transform(X_train_poly)
X_test_sc   = scaler_poly.transform(X_test_poly)

print(f"\n[SPLIT] Train: {X_train_raw.shape[0]} | Test: {X_test_raw.shape[0]}")


# =============================================================================
# CELL 4 — Hyperparameter Tuning via GridSearchCV
# =============================================================================
print("\n" + "=" * 60)
print("         HYPERPARAMETER TUNING (GridSearchCV, 5-fold CV)")
print("=" * 60)

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# -- Ridge --------------------------------------------------------------------
ridge_grid = GridSearchCV(
    Ridge(), {"alpha": [0.001, 0.01, 0.1, 1, 10, 50, 100, 200, 500]},
    cv=kf, scoring="r2", n_jobs=-1
)
ridge_grid.fit(X_train_sc, y_train)
best_ridge_alpha = ridge_grid.best_params_["alpha"]
print(f"[TUNE] Ridge  best alpha : {best_ridge_alpha}  (CV R2={ridge_grid.best_score_:.4f})")

# -- Lasso --------------------------------------------------------------------
lasso_grid = GridSearchCV(
    Lasso(max_iter=20_000), {"alpha": [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1]},
    cv=kf, scoring="r2", n_jobs=-1
)
lasso_grid.fit(X_train_sc, y_train)
best_lasso_alpha = lasso_grid.best_params_["alpha"]
print(f"[TUNE] Lasso  best alpha : {best_lasso_alpha}  (CV R2={lasso_grid.best_score_:.4f})")

# -- ElasticNet ---------------------------------------------------------------
en_grid = GridSearchCV(
    ElasticNet(max_iter=20_000),
    {"alpha": [0.001, 0.01, 0.1, 1], "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
    cv=kf, scoring="r2", n_jobs=-1
)
en_grid.fit(X_train_sc, y_train)
best_en_alpha    = en_grid.best_params_["alpha"]
best_en_l1ratio  = en_grid.best_params_["l1_ratio"]
print(f"[TUNE] ElasticNet best   : alpha={best_en_alpha}, l1_ratio={best_en_l1ratio}  "
      f"(CV R2={en_grid.best_score_:.4f})")

# -- Random Forest ------------------------------------------------------------
rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=RANDOM_STATE),
    {"n_estimators": [100, 200, 300],
     "max_depth"   : [None, 5, 10],
     "min_samples_split": [2, 5]},
    cv=kf, scoring="r2", n_jobs=-1
)
rf_grid.fit(X_train_poly, y_train)   # tree models don't need scaling
best_rf = rf_grid.best_params_
print(f"[TUNE] RandomForest best : {best_rf}  (CV R2={rf_grid.best_score_:.4f})")

# -- Gradient Boosting --------------------------------------------------------
gb_grid = GridSearchCV(
    GradientBoostingRegressor(random_state=RANDOM_STATE),
    {"n_estimators" : [100, 200, 300],
     "learning_rate": [0.05, 0.1, 0.2],
     "max_depth"    : [2, 3, 4]},
    cv=kf, scoring="r2", n_jobs=-1
)
gb_grid.fit(X_train_poly, y_train)
best_gb = gb_grid.best_params_
print(f"[TUNE] GradientBoosting  : {best_gb}  (CV R2={gb_grid.best_score_:.4f})")

# -- SVR ----------------------------------------------------------------------
svr_grid = GridSearchCV(
    SVR(),
    {"C": [0.1, 1, 10, 50, 100],
     "epsilon": [0.01, 0.1, 0.5],
     "kernel" : ["rbf", "poly"]},
    cv=kf, scoring="r2", n_jobs=-1
)
svr_grid.fit(X_train_sc, y_train)
best_svr = svr_grid.best_params_
print(f"[TUNE] SVR best          : {best_svr}  (CV R2={svr_grid.best_score_:.4f})")


# =============================================================================
# CELL 5 — Train Final Models with Best Hyperparameters
# =============================================================================
print("\n" + "=" * 60)
print("         TRAINING FINAL MODELS")
print("=" * 60)

# Linear models use scaled polynomial features
lin_model = LinearRegression()
lin_model.fit(X_train_sc, y_train)

ridge_model = Ridge(alpha=best_ridge_alpha, random_state=RANDOM_STATE)
ridge_model.fit(X_train_sc, y_train)

lasso_model = Lasso(alpha=best_lasso_alpha, random_state=RANDOM_STATE, max_iter=20_000)
lasso_model.fit(X_train_sc, y_train)

en_model = ElasticNet(alpha=best_en_alpha, l1_ratio=best_en_l1ratio,
                      random_state=RANDOM_STATE, max_iter=20_000)
en_model.fit(X_train_sc, y_train)

# Tree models use unscaled polynomial features
rf_model = RandomForestRegressor(**best_rf, random_state=RANDOM_STATE)
rf_model.fit(X_train_poly, y_train)

gb_model = GradientBoostingRegressor(**best_gb, random_state=RANDOM_STATE)
gb_model.fit(X_train_poly, y_train)

svr_model = SVR(**best_svr)
svr_model.fit(X_train_sc, y_train)

# -- Stacking Ensemble --------------------------------------------------------
# Combines predictions of base models via a Ridge meta-learner
base_estimators = [
    ("ridge", Pipeline([("sc", StandardScaler()),
                        ("m",  Ridge(alpha=best_ridge_alpha))])),
    ("rf",    RandomForestRegressor(**best_rf, random_state=RANDOM_STATE)),
    ("gb",    GradientBoostingRegressor(**best_gb, random_state=RANDOM_STATE)),
    ("svr",   Pipeline([("sc", StandardScaler()), ("m", SVR(**best_svr))])),
]
stack_model = StackingRegressor(
    estimators=base_estimators,
    final_estimator=Ridge(alpha=1.0),
    cv=5,
    n_jobs=-1,
)
stack_model.fit(X_train_poly, y_train)
print("[OK] All models trained (incl. Stacking Ensemble).")


# =============================================================================
# CELL 6 — Evaluate All Models
# =============================================================================
print("\n" + "=" * 60)
print("           FULL MODEL EVALUATION")
print("=" * 60)


def get_metrics(name, y_true, y_pred):
    """Return dict of evaluation metrics for a model."""
    return {
        "MAE" : round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "R2"  : round(r2_score(y_true, y_pred), 4),
    }


model_preds = {
    # Linear models — predict on scaled poly features
    "Linear Regression (poly)"  : lin_model.predict(X_test_sc),
    "Ridge (tuned + poly)"      : ridge_model.predict(X_test_sc),
    "Lasso (tuned + poly)"      : lasso_model.predict(X_test_sc),
    "ElasticNet (tuned + poly)" : en_model.predict(X_test_sc),
    "SVR (tuned + poly)"        : svr_model.predict(X_test_sc),
    # Tree models — predict on unscaled poly features
    "Random Forest (tuned)"     : rf_model.predict(X_test_poly),
    "Gradient Boosting (tuned)" : gb_model.predict(X_test_poly),
    "Stacking Ensemble"         : stack_model.predict(X_test_poly),
}

results = {name: get_metrics(name, y_test, pred)
           for name, pred in model_preds.items()}

results_df = pd.DataFrame(results).T.sort_values("R2", ascending=False)
results_df.index.name = "Model"

print("\n-- Evaluation Summary (sorted by R2) -------------------------------")
print(results_df.to_string())

best_model_name = results_df["R2"].idxmax()
best_r2         = results_df.loc[best_model_name, "R2"]
print(f"\n[BEST] {best_model_name}  |  R2 = {best_r2}  |  "
      f"RMSE = {results_df.loc[best_model_name, 'RMSE']}")

# -- Improvement over baseline ------------------------------------------------
baseline_r2 = 0.8994
improvement  = (best_r2 - baseline_r2) * 100
print(f"\n[GAIN] Baseline R2 : {baseline_r2}  ->  Enhanced R2 : {best_r2}")
print(f"[GAIN] Improvement  : +{improvement:.2f} percentage points")


# =============================================================================
# CELL 7 — Cross-Validation Scores (5-fold) for Top 3 Models
# =============================================================================
print("\n" + "=" * 60)
print("           5-FOLD CROSS-VALIDATION (Top Models)")
print("=" * 60)

top3_names = results_df.head(3).index.tolist()
cv_results  = {}

for name in top3_names:
    if "Random Forest" in name:
        cv = cross_val_score(rf_model,  X_poly, y, cv=kf, scoring="r2")
    elif "Gradient"    in name:
        cv = cross_val_score(gb_model,  X_poly, y, cv=kf, scoring="r2")
    elif "Stacking"    in name:
        # Re-run stacking pipeline on full poly features
        stack_cv = StackingRegressor(
            estimators=base_estimators,
            final_estimator=Ridge(alpha=1.0), cv=5, n_jobs=-1
        )
        cv = cross_val_score(stack_cv, X_poly, y, cv=kf, scoring="r2")
    elif "SVR" in name:
        cv = cross_val_score(
            Pipeline([("sc", StandardScaler()), ("m", SVR(**best_svr))]),
            X_poly, y, cv=kf, scoring="r2"
        )
    elif "ElasticNet" in name:
        cv = cross_val_score(
            Pipeline([("sc", StandardScaler()),
                      ("m", ElasticNet(alpha=best_en_alpha,
                                       l1_ratio=best_en_l1ratio,
                                       max_iter=20_000))]),
            X_poly, y, cv=kf, scoring="r2"
        )
    else:
        cv = cross_val_score(
            Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=best_ridge_alpha))]),
            X_poly, y, cv=kf, scoring="r2"
        )
    cv_results[name] = {"CV Mean R2": round(cv.mean(), 4),
                        "CV Std"    : round(cv.std(),  4)}
    print(f"  {name:<35} CV R2 = {cv.mean():.4f} (+/- {cv.std():.4f})")

cv_df = pd.DataFrame(cv_results).T
print("\n[CV Summary]")
print(cv_df.to_string())


# =============================================================================
# CELL 8 — Visualisations
# =============================================================================
print("\n" + "=" * 60)
print("           VISUALISATIONS")
print("=" * 60)

top_colors = ["#4A90D9", "#E8773D", "#5BAD6F", "#9B59B6",
              "#F39C12", "#E74C3C", "#1ABC9C", "#2C3E50"]

# -- 8a: Actual vs Predicted (all models) ------------------------------------
n_models = len(model_preds)
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
axes      = axes.flatten()

for ax, (name, y_pred), color in zip(axes, model_preds.items(), top_colors):
    r2 = results[name]["R2"]
    ax.scatter(y_test, y_pred, alpha=0.75, color=color,
               edgecolors="white", linewidths=0.4, s=55)
    lims = [min(y_test.min(), y_pred.min()) - 0.5,
            max(y_test.max(), y_pred.max()) + 0.5]
    ax.plot(lims, lims, "r--", linewidth=1.5)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual Sales ($K)", fontsize=9)
    ax.set_ylabel("Predicted Sales ($K)", fontsize=9)
    ax.set_title(name, fontweight="bold", fontsize=9)
    ax.text(0.05, 0.90, f"R2 = {r2}", transform=ax.transAxes, fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7, boxstyle="round,pad=0.3"))

fig.suptitle("Actual vs Predicted — All Enhanced Models",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("enhanced_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("[SAVED] enhanced_actual_vs_predicted.png")

# -- 8b: Model R2 Comparison Bar Chart ----------------------------------------
fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = top_colors[:len(results_df)]
bars = ax.bar(results_df.index, results_df["R2"], color=bar_colors,
              edgecolor="white", linewidth=0.8)
ax.axhline(baseline_r2, color="crimson", linestyle="--",
           linewidth=1.5, label=f"Baseline R2 = {baseline_r2}")

for bar, val in zip(bars, results_df["R2"]):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{val:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_ylabel("R2 Score", fontweight="bold")
ax.set_title("Model R2 Comparison — Baseline vs Enhanced", fontweight="bold")
ax.set_xticks(range(len(results_df)))
ax.set_xticklabels(
    [n.replace(" (", "\n(").replace(" +", "\n+") for n in results_df.index],
    fontsize=7.5, rotation=10
)
ax.set_ylim(0.85, 1.005)
ax.legend()
plt.tight_layout()
plt.savefig("enhanced_model_comparison.png", bbox_inches="tight")
plt.close()
print("[SAVED] enhanced_model_comparison.png")

# -- 8c: Residuals — Best Model -----------------------------------------------
best_pred = model_preds[best_model_name]
residuals = y_test - best_pred

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Residuals vs Predicted
axes[0].scatter(best_pred, residuals, alpha=0.75, color="#4A90D9",
                edgecolors="white", linewidths=0.4, s=65)
axes[0].axhline(0, color="crimson", linestyle="--", linewidth=1.5)
axes[0].set_xlabel("Predicted Sales ($K)", fontweight="bold")
axes[0].set_ylabel("Residuals", fontweight="bold")
axes[0].set_title(f"Residuals vs Predicted\n({best_model_name})", fontweight="bold")

# Distribution of residuals
sns.histplot(residuals, kde=True, ax=axes[1], color="#5BAD6F", bins=15)
axes[1].axvline(0, color="crimson", linestyle="--", linewidth=1.5)
axes[1].set_xlabel("Residuals", fontweight="bold")
axes[1].set_title(f"Residual Distribution\n({best_model_name})", fontweight="bold")

fig.suptitle("Residual Analysis — Best Model",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("enhanced_residuals.png", bbox_inches="tight")
plt.close()
print("[SAVED] enhanced_residuals.png")

# -- 8d: Feature Importance (Random Forest) -----------------------------------
importances = rf_model.feature_importances_
feat_imp_df = pd.Series(importances, index=feat_names).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors_fi = ["#4A90D9" if v >= feat_imp_df.median() else "#AEC6CF"
             for v in feat_imp_df]
feat_imp_df.plot(kind="barh", ax=ax, color=colors_fi, edgecolor="white")
ax.set_title("Random Forest — Feature Importance", fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", bbox_inches="tight")
plt.close()
print("[SAVED] feature_importance.png")


# =============================================================================
# CELL 9 — Save Best Enhanced Model
# =============================================================================
print("\n" + "=" * 60)
print("           SAVING BEST ENHANCED MODEL")
print("=" * 60)

MODEL_DIR = "saved_models_enhanced"
os.makedirs(MODEL_DIR, exist_ok=True)

# Map model name to object
model_objects = {
    "Linear Regression (poly)"  : lin_model,
    "Ridge (tuned + poly)"      : ridge_model,
    "Lasso (tuned + poly)"      : lasso_model,
    "ElasticNet (tuned + poly)" : en_model,
    "SVR (tuned + poly)"        : svr_model,
    "Random Forest (tuned)"     : rf_model,
    "Gradient Boosting (tuned)" : gb_model,
    "Stacking Ensemble"         : stack_model,
}

best_model_obj = model_objects[best_model_name]

# Determine if this model needs scaling
needs_scaling = any(tag in best_model_name
                    for tag in ["Linear", "Ridge", "Lasso", "ElasticNet", "SVR"])

joblib.dump(best_model_obj,  os.path.join(MODEL_DIR, "best_model.pkl"))
joblib.dump(scaler_poly,     os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(poly,            os.path.join(MODEL_DIR, "poly_transformer.pkl"))
joblib.dump({
    "best_model"   : best_model_name,
    "features"     : FEATURES,
    "target"       : TARGET,
    "r2_test"      : best_r2,
    "baseline_r2"  : baseline_r2,
    "improvement"  : round(improvement, 4),
    "needs_scaling": needs_scaling,
    "random_state" : RANDOM_STATE,
    "poly_degree"  : 2,
    "train_samples": X_train_poly.shape[0],
    "test_samples" : X_test_poly.shape[0],
}, os.path.join(MODEL_DIR, "metadata.pkl"))

print(f"[SAVED] Best model : {best_model_name}")
print(f"[SAVED] Location   : {MODEL_DIR}/")


# =============================================================================
# CELL 10 — Inference Demo (Load & Predict)
# =============================================================================
print("\n" + "=" * 60)
print("           INFERENCE DEMO")
print("=" * 60)

loaded_model  = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
loaded_scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
loaded_poly   = joblib.load(os.path.join(MODEL_DIR, "poly_transformer.pkl"))
loaded_meta   = joblib.load(os.path.join(MODEL_DIR, "metadata.pkl"))

print(f"[LOAD] Model    : {loaded_meta['best_model']}")
print(f"[LOAD] Features : {loaded_meta['features']}")

# Sample prediction: TV=$150K, Radio=$30K, Newspaper=$40K
raw_input  = np.array([[150, 30, 40]])
poly_input = loaded_poly.transform(raw_input)

if loaded_meta["needs_scaling"]:
    poly_input = loaded_scaler.transform(poly_input)

predicted_sales = loaded_model.predict(poly_input)[0]

print(f"\n[INPUT]  TV=$150K | Radio=$30K | Newspaper=$40K")
print(f"[PRED]   Predicted Sales -> ${predicted_sales:.4f}K")

print("\n" + "=" * 60)
print("[DONE] Enhanced Sales Prediction Pipeline Complete!")
print(f"       Baseline R2 = {baseline_r2}  |  Enhanced R2 = {best_r2}")
print(f"       Improvement = +{improvement:.2f} percentage points")
print("=" * 60)
