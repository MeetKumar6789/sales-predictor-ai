<div align="center">

<img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
<img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white"/>
<img src="https://img.shields.io/badge/R²%20Score-0.99-brightgreen?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>

<br/><br/>

# 📊 Sales Predictor AI

### _Predict advertising sales with 99% accuracy using Machine Learning_

**TV · Radio · Newspaper budgets → Predicted Sales revenue**

[🚀 Live Demo](#running-the-app) · [📖 Docs](#project-structure) · [🤖 Models](#models--results)

---

</div>

## ✨ Overview

**Sales Predictor AI** is a complete, production-ready Machine Learning pipeline that predicts product sales based on advertising budgets across **TV**, **Radio**, and **Newspaper** channels.

It includes:
- 🔬 **8 ML models** trained and benchmarked
- 🏆 **Random Forest** as best model with **R² = 0.9900**
- 🎛️ **Interactive Streamlit dashboard** with live predictions
- 📊 **Plotly visualisations** — sensitivity analysis, heatmaps, leaderboards
- 💾 **Saved model artifacts** for instant inference

---

## 🖥️ App Preview

| 🎯 Predict Tab | 📊 Analytics Tab | 🔬 Model Info |
|---|---|---|
| Live budget sliders | Dataset EDA & heatmaps | Full model leaderboard |
| Donut budget chart | Scatter + trendlines | Metrics comparison table |
| Sensitivity analysis | Correlation matrix | Improvement highlights |

> 🌌 **Dark glassmorphism** theme · Built with Streamlit + Plotly

---

## 🚀 Quick Start

### 1 · Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/sales-predictor-ai.git
cd sales-predictor-ai
```

### 2 · Install dependencies
```bash
pip install -r requirements.txt
```

### 3 · Train the model (first time only)
```bash
python sales_prediction_enhanced.py
```

### 4 · Launch the app
```bash
streamlit run app.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser. 🎉

---

## 📁 Project Structure

```
sales-predictor-ai/
│
├── 📄 app.py                          # Streamlit frontend (3 tabs)
├── 📄 sales_prediction.py             # Baseline pipeline (R² = 0.8994)
├── 📄 sales_prediction_enhanced.py    # Enhanced pipeline (R² = 0.9900)
├── 📄 requirements.txt                # All dependencies
│
├── 📂 saved_models/                   # Baseline model artifacts
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── metadata.pkl
│
├── 📂 saved_models_enhanced/          # Enhanced model artifacts ⭐
│   ├── best_model.pkl                 # Random Forest (tuned)
│   ├── scaler.pkl                     # StandardScaler
│   ├── poly_transformer.pkl           # PolynomialFeatures (degree=2)
│   └── metadata.pkl                   # Model metadata & scores
│
└── 📊 *.png                           # Auto-generated plots
```

---

## 🤖 Models & Results

### Accuracy Comparison (Test Set — 40 samples)

| Rank | Model | MAE | RMSE | R² |
|:---:|:---|:---:|:---:|:---:|
| 🥇 | **Random Forest (tuned)** | 0.4285 | 0.5608 | **0.9900** |
| 🥈 | Stacking Ensemble | 0.4365 | 0.5839 | 0.9892 |
| 🥉 | ElasticNet (tuned + poly) | 0.4835 | 0.6096 | 0.9882 |
| 4 | Lasso (tuned + poly) | 0.4839 | 0.6092 | 0.9882 |
| 5 | Ridge (tuned + poly) | 0.5206 | 0.6362 | 0.9872 |
| 6 | Linear Regression (poly) | 0.5262 | 0.6426 | 0.9869 |
| 7 | Gradient Boosting (tuned) | 0.4947 | 0.6802 | 0.9853 |
| 8 | SVR (tuned + poly) | 0.7141 | 1.0430 | 0.9655 |
| ❌ | *Baseline Linear Regression* | *1.4608* | *1.7816* | *0.8994* |

### 📈 Improvement

```
Baseline R²  →  0.8994
Enhanced R²  →  0.9900
────────────────────────
Gain         → +9.06 percentage points
RMSE reduced →  1.7816 → 0.5608  (-68.5%)
```

---

## 🔑 Key Techniques

| Technique | Detail | Impact |
|---|---|---|
| **Polynomial Features** | Degree=2 → 3 features expand to 9 | Major ↑ |
| **TV×Radio Interaction** | Correlation 0.9639 with Sales | Biggest single gain |
| **GridSearchCV** | 5-fold CV hyperparameter tuning | Optimal alphas & depths |
| **Random Forest** | 300 estimators, max_depth=10 | Best generalization |
| **Stacking Ensemble** | Ridge + RF + GradBoost + SVR meta-learner | Near-best CV score |

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Advertising Dataset](https://github.com/selva86/datasets) |
| Samples | 200 |
| Features | TV, Radio, Newspaper (advertising budgets in $K) |
| Target | Sales ($K) |
| Missing Values | None |
| Train / Test | 160 / 40 (80% / 20%, `random_state=42`) |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| ML Framework | scikit-learn 1.3+ |
| Frontend | Streamlit 1.35+ |
| Charts | Plotly Express + Graph Objects |
| Data | Pandas, NumPy |
| Model Saving | joblib |
| Visualisations | Matplotlib, Seaborn |

---

## 📦 Requirements

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
joblib>=1.3
streamlit>=1.35
plotly>=5.0
statsmodels>=0.14
```

---

## 🔮 Sample Prediction

```python
import joblib, numpy as np

# Load artifacts
model  = joblib.load("saved_models_enhanced/best_model.pkl")
scaler = joblib.load("saved_models_enhanced/scaler.pkl")
poly   = joblib.load("saved_models_enhanced/poly_transformer.pkl")

# Predict → TV=$150K, Radio=$30K, Newspaper=$40K
X = poly.transform(np.array([[150, 30, 40]]))
print(f"Predicted Sales: ${model.predict(X)[0]:.2f}K")
# Output: Predicted Sales: $16.01K
```

---

## 📜 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<div align="center">

Made with ❤️ using Python · scikit-learn · Streamlit

⭐ **Star this repo if you found it useful!**

</div>
