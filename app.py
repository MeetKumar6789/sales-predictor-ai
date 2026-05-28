"""
Sales Prediction — Streamlit Frontend
======================================
A premium, interactive dashboard for predicting Sales from
TV, Radio and Newspaper advertising budgets.

Run with:
    streamlit run app.py
"""

import sys
import os
import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Sales Predictor AI",
    page_icon   = "📊",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS — premium dark glassmorphism theme ─────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #e8e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.1);
}
[data-testid="stSidebar"] * { color: #e8e8f0 !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 16px !important;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.4);
}
[data-testid="metric-container"] label { color: #a78bfa !important; font-size:0.8rem !important; }
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #ffffff !important; font-size: 1.8rem !important; font-weight: 700 !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.78rem !important;
}

/* ── Sliders ── */
[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #a78bfa, #6366f1) !important;
}
.stSlider label { color: #c4b5fd !important; font-weight: 600; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #a78bfa);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.6rem 2rem;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.5px;
    transition: all 0.25s ease;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(99,102,241,0.5);
}

/* ── Prediction result box ── */
.pred-box {
    background: linear-gradient(135deg, rgba(99,102,241,0.25), rgba(167,139,250,0.25));
    border: 1px solid rgba(167,139,250,0.5);
    border-radius: 20px;
    padding: 28px 32px;
    text-align: center;
    backdrop-filter: blur(12px);
    margin-top: 12px;
}
.pred-label { color: #c4b5fd; font-size: 0.95rem; font-weight: 500; margin-bottom: 6px; }
.pred-value { color: #ffffff; font-size: 3rem; font-weight: 800; letter-spacing: -1px; }
.pred-unit  { color: #a78bfa; font-size: 1rem; font-weight: 500; }

/* ── Section headers ── */
.section-header {
    background: rgba(255,255,255,0.05);
    border-left: 4px solid #6366f1;
    border-radius: 0 12px 12px 0;
    padding: 10px 18px;
    margin: 20px 0 14px 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: #e8e8f0;
}

/* ── Info / warning boxes ── */
[data-testid="stInfo"]    { background: rgba(99,102,241,0.15); border-color: #6366f1; border-radius:12px; }
[data-testid="stSuccess"] { background: rgba(16,185,129,0.15); border-color: #10b981; border-radius:12px; }
[data-testid="stWarning"] { background: rgba(245,158,11,0.15);  border-color: #f59e0b; border-radius:12px; }

/* ── Tabs ── */
[data-testid="stTabs"] button {
    color: #c4b5fd !important;
    font-weight: 600;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #ffffff !important;
    border-bottom: 3px solid #6366f1 !important;
}

/* ── Plotly charts background transparency ── */
.js-plotly-plot .plotly { border-radius: 16px; }

/* ── Dividers ── */
hr { border-color: rgba(255,255,255,0.1); margin: 20px 0; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═════════════════════════════════════════════════════════════════════════════
ENHANCED_DIR = "saved_models_enhanced"
BASIC_DIR    = "saved_models"

@st.cache_resource(show_spinner=False)
def load_model_artifacts(model_dir: str, enhanced: bool):
    """Load model, scaler, poly transformer and metadata from disk."""
    model  = joblib.load(os.path.join(model_dir, "best_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    meta   = joblib.load(os.path.join(model_dir, "metadata.pkl"))
    poly   = joblib.load(os.path.join(model_dir, "poly_transformer.pkl")) if enhanced else None
    return model, scaler, poly, meta


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    use_enhanced = st.toggle("🚀 Use Enhanced Model (R²=0.99)", value=True)

    if use_enhanced and os.path.exists(ENHANCED_DIR):
        model, scaler, poly, meta = load_model_artifacts(ENHANCED_DIR, enhanced=True)
        model_label = meta.get("best_model", "Enhanced Model")
        model_r2    = meta.get("r2_test", meta.get("r2_score", 0.99))
    elif os.path.exists(BASIC_DIR):
        model, scaler, poly, meta = load_model_artifacts(BASIC_DIR, enhanced=False)
        model_label = meta.get("best_model", "Linear Regression")
        model_r2    = meta.get("r2_score", 0.8994)
        use_enhanced = False
    else:
        st.error("No saved model found! Please run the prediction script first.")
        st.stop()

    st.markdown(f"**Active Model:**")
    st.info(f"🤖 {model_label}")

    st.markdown("**Model Performance:**")
    st.success(f"📈 R² Score = **{model_r2}**")

    st.markdown("---")
    st.markdown("**About the Dataset**")
    st.markdown("""
    - 📂 Advertising Dataset
    - 🔢 200 samples
    - 🎯 Target: Sales ($K)
    - 📥 Features: TV, Radio, Newspaper
    """)

    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn · Plotly")


# ═════════════════════════════════════════════════════════════════════════════
# HEADER
# ═════════════════════════════════════════════════════════════════════════════
col_logo, col_title = st.columns([1, 8])
with col_title:
    st.markdown("""
    <h1 style='color:#ffffff; font-size:2.6rem; font-weight:800;
               margin-bottom:0; letter-spacing:-1px;'>
        📊 Sales Predictor <span style='color:#a78bfa;'>AI</span>
    </h1>
    <p style='color:#a0a0c0; font-size:1rem; margin-top:4px;'>
        Predict advertising sales from TV · Radio · Newspaper budgets using
        Machine Learning
    </p>
    """, unsafe_allow_html=True)

st.markdown("---")


# ═════════════════════════════════════════════════════════════════════════════
# TABS
# ═════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📊 Analytics", "🔬 Model Info"])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">💡 Enter Advertising Budgets</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        tv = st.slider("📺 TV Budget ($K)", min_value=0.0, max_value=300.0,
                       value=150.0, step=0.5,
                       help="Television advertising spend in $K")
    with col2:
        radio = st.slider("📻 Radio Budget ($K)", min_value=0.0, max_value=50.0,
                          value=30.0, step=0.5,
                          help="Radio advertising spend in $K")
    with col3:
        newspaper = st.slider("📰 Newspaper Budget ($K)", min_value=0.0, max_value=115.0,
                              value=40.0, step=0.5,
                              help="Newspaper advertising spend in $K")

    total_budget = tv + radio + newspaper

    # ── Predict ──────────────────────────────────────────────────────────────
    def predict_sales(tv_val, radio_val, newspaper_val):
        """Run prediction pipeline and return predicted sales."""
        raw = np.array([[tv_val, radio_val, newspaper_val]])
        if poly is not None:
            raw = poly.transform(raw)
        needs_sc = meta.get("needs_scaling", True) if use_enhanced else True
        if needs_sc:
            raw = scaler.transform(raw)
        return float(model.predict(raw)[0])

    predicted = predict_sales(tv, radio, newspaper)

    # ── Result display ────────────────────────────────────────────────────────
    st.markdown("")
    col_r1, col_r2, col_r3 = st.columns([1, 2, 1])
    with col_r2:
        st.markdown(f"""
        <div class="pred-box">
            <div class="pred-label">Predicted Sales</div>
            <div class="pred-value">${predicted:,.2f}K</div>
            <div class="pred-unit">≈ ${predicted*1000:,.0f} total revenue</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── KPI metrics ──────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("📺 TV Budget",        f"${tv:.1f}K",        f"{tv/total_budget*100:.1f}% of total" if total_budget > 0 else "0%")
    with m2:
        st.metric("📻 Radio Budget",     f"${radio:.1f}K",     f"{radio/total_budget*100:.1f}% of total" if total_budget > 0 else "0%")
    with m3:
        st.metric("📰 Newspaper Budget", f"${newspaper:.1f}K", f"{newspaper/total_budget*100:.1f}% of total" if total_budget > 0 else "0%")
    with m4:
        roi = (predicted / total_budget * 100) if total_budget > 0 else 0
        st.metric("💰 ROI",             f"${predicted:.2f}K",  f"{roi:.1f}x return")

    st.markdown("---")

    # ── Budget breakdown donut chart ──────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Budget Allocation</div>',
                unsafe_allow_html=True)

    col_d1, col_d2 = st.columns([1, 1])

    with col_d1:
        if total_budget > 0:
            fig_donut = go.Figure(go.Pie(
                labels=["TV", "Radio", "Newspaper"],
                values=[tv, radio, newspaper],
                hole=0.60,
                marker=dict(colors=["#6366f1", "#a78bfa", "#c4b5fd"],
                            line=dict(color="#0f0c29", width=2)),
                textinfo="label+percent",
                textfont=dict(color="white", size=13),
            ))
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(0,0,0,0)",
                font=dict(color="white", family="Inter"),
                legend=dict(font=dict(color="white")),
                annotations=[dict(text=f"${total_budget:.0f}K<br>Total",
                                  x=0.5, y=0.5, font_size=14,
                                  font_color="white", showarrow=False)],
                margin=dict(t=20, b=20, l=20, r=20),
                height=320,
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("Set at least one budget to see allocation.")

    with col_d2:
        # What-if sensitivity: vary each channel ±50% and plot effect
        channels   = {"TV": (tv, "📺"), "Radio": (radio, "📻"), "Newspaper": (newspaper, "📰")}
        variations = np.linspace(-50, 50, 21)   # percentage change
        fig_sens   = go.Figure()
        colors_s   = ["#6366f1", "#a78bfa", "#10b981"]

        for (ch_name, (ch_val, _)), color in zip(channels.items(), colors_s):
            preds_s = []
            for pct in variations:
                new_val = max(0, ch_val * (1 + pct / 100))
                tv_v      = new_val if ch_name == "TV"        else tv
                radio_v   = new_val if ch_name == "Radio"     else radio
                news_v    = new_val if ch_name == "Newspaper" else newspaper
                preds_s.append(predict_sales(tv_v, radio_v, news_v))

            fig_sens.add_trace(go.Scatter(
                x=variations, y=preds_s, mode="lines",
                name=ch_name, line=dict(color=color, width=2.5),
            ))

        fig_sens.add_hline(y=predicted, line_dash="dot",
                           line_color="white", opacity=0.4,
                           annotation_text=f"Current: ${predicted:.2f}K",
                           annotation_font_color="white")
        fig_sens.update_layout(
            title=dict(text="Budget Sensitivity Analysis", font=dict(color="white")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(255,255,255,0.03)",
            font=dict(color="white", family="Inter"),
            xaxis=dict(title="Budget Change (%)", gridcolor="rgba(255,255,255,0.08)",
                       color="white"),
            yaxis=dict(title="Predicted Sales ($K)", gridcolor="rgba(255,255,255,0.08)",
                       color="white"),
            legend=dict(font=dict(color="white")),
            height=320,
            margin=dict(t=50, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_sens, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANALYTICS (Dataset EDA)
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📂 Dataset Overview</div>',
                unsafe_allow_html=True)

    @st.cache_data(show_spinner=False)
    def load_data():
        url = "https://raw.githubusercontent.com/selva86/datasets/master/Advertising.csv"
        df  = pd.read_csv(url, index_col=0)
        df.columns = [c.strip().title() for c in df.columns]
        actual = {c.lower(): c for c in df.columns}
        feat   = [actual.get(f, f) for f in ["tv", "radio", "newspaper"]]
        tgt    = actual.get("sales", "Sales")
        return df, feat, tgt

    df, FEAT, TGT = load_data()

    # Stats row
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Rows",        "200")
    s2.metric("Features",    "3")
    s3.metric("Avg Sales",   f"${df[TGT].mean():.2f}K")
    s4.metric("Max Sales",   f"${df[TGT].max():.2f}K")

    col_t1, col_t2 = st.columns([1, 1])

    with col_t1:
        st.markdown("**Dataset Sample**")
        st.dataframe(
            df.head(10).style.background_gradient(cmap="Purples"),
            height=280, use_container_width=True
        )
    with col_t2:
        st.markdown("**Descriptive Statistics**")
        st.dataframe(
            df.describe().round(2).style.background_gradient(cmap="Purples"),
            height=280, use_container_width=True
        )

    st.markdown("---")

    # ── Scatter plots ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Feature vs Sales Relationships</div>',
                unsafe_allow_html=True)

    col_f1, col_f2, col_f3 = st.columns(3)
    chan_colors = {"Tv": "#6366f1", "Radio": "#a78bfa", "Newspaper": "#10b981"}

    for col_widget, feat in zip([col_f1, col_f2, col_f3], FEAT):
        with col_widget:
            color = chan_colors.get(feat, "#6366f1")

            # Manual numpy trendline — no statsmodels dependency
            x_vals  = df[feat].values
            y_vals  = df[TGT].values
            z       = np.polyfit(x_vals, y_vals, 1)
            p       = np.poly1d(z)
            x_line  = np.linspace(x_vals.min(), x_vals.max(), 200)
            y_line  = p(x_line)

            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=x_vals, y=y_vals, mode="markers",
                marker=dict(color=color, size=7, opacity=0.75,
                            line=dict(color="white", width=0.5)),
                name="Data",
                hovertemplate=f"{feat}=%{{x}}<br>{TGT}=%{{y}}<extra></extra>",
            ))
            fig_sc.add_trace(go.Scatter(
                x=x_line, y=y_line, mode="lines",
                line=dict(color="#f59e0b", width=2, dash="dash"),
                name="Trend",
            ))
            fig_sc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(255,255,255,0.03)",
                font=dict(color="white", family="Inter"),
                xaxis=dict(title=f"{feat} Budget ($K)",
                           gridcolor="rgba(255,255,255,0.08)", color="white"),
                yaxis=dict(title="Sales ($K)",
                           gridcolor="rgba(255,255,255,0.08)", color="white"),
                title=dict(text=f"{feat} vs Sales",
                           font=dict(color="white", size=13)),
                legend=dict(font=dict(color="white"), bgcolor="rgba(0,0,0,0)"),
                height=300,
                margin=dict(t=40, b=40, l=50, r=20),
                showlegend=True,
            )
            st.plotly_chart(fig_sc, use_container_width=True)

    # ── Correlation heatmap ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔥 Correlation Heatmap</div>',
                unsafe_allow_html=True)
    corr = df.corr(numeric_only=True)
    fig_heat = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Feature Correlation Matrix",
    )
    fig_heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        font=dict(color="white", family="Inter"),
        title=dict(font=dict(color="white")),
        coloraxis_colorbar=dict(tickfont=dict(color="white")),
        height=380,
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INFO
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">🏆 Model Leaderboard</div>',
                unsafe_allow_html=True)

    leaderboard = pd.DataFrame({
        "Model"  : ["Random Forest (tuned)", "Stacking Ensemble",
                    "ElasticNet (tuned+poly)", "Lasso (tuned+poly)",
                    "Ridge (tuned+poly)", "Linear Regression (poly)",
                    "Gradient Boosting", "SVR (tuned+poly)",
                    "Linear Regression (baseline)"],
        "MAE"    : [0.4285, 0.4365, 0.4835, 0.4839, 0.5206, 0.5262, 0.4947, 0.7141, 1.4608],
        "RMSE"   : [0.5608, 0.5839, 0.6096, 0.6092, 0.6362, 0.6426, 0.6802, 1.0430, 1.7816],
        "R2"     : [0.9900, 0.9892, 0.9882, 0.9882, 0.9872, 0.9869, 0.9853, 0.9655, 0.8994],
        "Type"   : ["Enhanced"]*8 + ["Baseline"],
    })

    fig_lb = go.Figure()
    colors_lb = ["#6366f1" if t == "Enhanced" else "#ef4444"
                 for t in leaderboard["Type"]]

    fig_lb.add_trace(go.Bar(
        y=leaderboard["Model"],
        x=leaderboard["R2"],
        orientation="h",
        marker=dict(color=colors_lb, line=dict(color="rgba(0,0,0,0)", width=0)),
        text=[f"R²={v}" for v in leaderboard["R2"]],
        textposition="outside",
        textfont=dict(color="white", size=11),
        hovertemplate="<b>%{y}</b><br>R²=%{x}<extra></extra>",
    ))
    fig_lb.add_vline(x=0.8994, line_dash="dot", line_color="#ef4444",
                     annotation_text="Baseline", annotation_font_color="#ef4444")
    fig_lb.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(255,255,255,0.03)",
        font=dict(color="white", family="Inter"),
        xaxis=dict(title="R² Score", range=[0.85, 1.02],
                   gridcolor="rgba(255,255,255,0.08)", color="white"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)", color="white",
                   autorange="reversed"),
        height=480,
        margin=dict(t=20, b=40, l=20, r=80),
    )
    st.plotly_chart(fig_lb, use_container_width=True)

    # ── Model comparison table ────────────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Detailed Metrics Table</div>',
                unsafe_allow_html=True)
    st.dataframe(
        leaderboard.drop("Type", axis=1)
                   .style
                   .background_gradient(subset=["R2"],  cmap="Greens")
                   .background_gradient(subset=["MAE","RMSE"], cmap="Reds_r")
                   .format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}"}),
        use_container_width=True, height=360
    )

    # ── Improvement highlight ─────────────────────────────────────────────────
    st.markdown("---")
    ci1, ci2, ci3 = st.columns(3)
    ci1.metric("Baseline R²",  "0.8994",  label_visibility="visible")
    ci2.metric("Enhanced R²",  "0.9900",  "+9.06 pp",  delta_color="normal")
    ci3.metric("RMSE Reduced", "1.7816 → 0.5608", "-68.5%", delta_color="inverse")

    st.markdown("---")
    st.markdown("""
    <div style='background:rgba(99,102,241,0.12); border:1px solid rgba(99,102,241,0.4);
                border-radius:14px; padding:20px;'>
    <h4 style='color:#a78bfa; margin-top:0;'>🔑 What Made the Difference</h4>
    <ul style='color:#d0d0e8; line-height:1.9;'>
        <li><b style='color:#c4b5fd;'>Polynomial Features (degree=2)</b> — 3 features expanded to 9,
            including <code>TV × Radio</code> which has <b>0.9639</b> correlation with Sales</li>
        <li><b style='color:#c4b5fd;'>GridSearchCV Hyperparameter Tuning</b> — 5-fold CV on all models</li>
        <li><b style='color:#c4b5fd;'>Random Forest</b> — 300 estimators, depth=10, handles non-linearity naturally</li>
        <li><b style='color:#c4b5fd;'>Stacking Ensemble</b> — combines Ridge + RF + GradBoost + SVR</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#6b6b8a; font-size:0.82rem;'>
    Sales Predictor AI &nbsp;·&nbsp; Built with Streamlit + scikit-learn + Plotly
    &nbsp;·&nbsp; Advertising Dataset (200 samples) &nbsp;·&nbsp; Best Model R² = 0.99
</p>
""", unsafe_allow_html=True)
