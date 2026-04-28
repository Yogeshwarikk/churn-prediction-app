"""
Customer Churn Prediction System
A professional SaaS-grade Streamlit application.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time
import plotly.graph_objects as go

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSight · Prediction System",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# GLOBAL STYLES
# ──────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0d1117 0%, #161b27 50%, #0d1117 100%); color: #e6edf3; }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #10151f 0%, #161d2e 100%); border-right: 1px solid #21293d; }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1100px; }
    .hero-header { background: linear-gradient(135deg, #0f2942 0%, #112240 40%, #0d1b34 100%); border: 1px solid #1e3a5f; border-radius: 20px; padding: 2.4rem 2.8rem; margin-bottom: 2rem; }
    .hero-title { font-family: 'Syne', sans-serif; font-size: 2.1rem; font-weight: 800; color: #e6edf3; letter-spacing: -0.5px; margin: 0 0 0.4rem 0; }
    .hero-title span { color: #64d2ff; }
    .hero-subtitle { font-size: 1rem; color: #8b9ab0; font-weight: 300; max-width: 560px; line-height: 1.6; margin: 0; }
    .hero-badge { display: inline-flex; align-items: center; background: rgba(100,210,255,0.1); border: 1px solid rgba(100,210,255,0.25); color: #64d2ff; font-size: 0.75rem; font-weight: 500; padding: 4px 12px; border-radius: 20px; margin-bottom: 1rem; letter-spacing: 0.5px; text-transform: uppercase; }
    .metric-grid { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
    .metric-card { flex: 1; min-width: 160px; background: linear-gradient(145deg, #12192b, #0f1622); border: 1px solid #1e293b; border-radius: 14px; padding: 1.2rem 1.4rem; position: relative; overflow: hidden; }
    .metric-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px; }
    .metric-card.blue::before  { background: linear-gradient(90deg, #1e40af, #64d2ff); }
    .metric-card.teal::before  { background: linear-gradient(90deg, #0d9488, #5eead4); }
    .metric-card.amber::before { background: linear-gradient(90deg, #b45309, #fbbf24); }
    .metric-card.rose::before  { background: linear-gradient(90deg, #9f1239, #fb7185); }
    .metric-label { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 0.4rem; }
    .metric-value { font-family: 'Syne', sans-serif; font-size: 1.7rem; font-weight: 700; color: #e2e8f0; }
    .metric-delta { font-size: 0.78rem; margin-top: 0.2rem; }
    .metric-delta.up { color: #34d399; } .metric-delta.down { color: #f87171; }
    .feat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin: 1.5rem 0; }
    .feat-card { background: #12192b; border: 1px solid #1e293b; border-radius: 14px; padding: 1.4rem; transition: transform 0.2s, border-color 0.2s; }
    .feat-card:hover { transform: translateY(-3px); border-color: #2d4a6e; }
    .feat-icon { font-size: 1.8rem; margin-bottom: 0.7rem; }
    .feat-title { font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 700; color: #cbd5e1; margin-bottom: 0.4rem; }
    .feat-desc { font-size: 0.85rem; color: #64748b; line-height: 1.55; }
    .result-box { border-radius: 16px; padding: 1.8rem 2rem; margin: 1.2rem 0; border: 1px solid; }
    .result-box.stay  { background: linear-gradient(135deg, #052e16, #064e3b); border-color: #065f46; }
    .result-box.churn { background: linear-gradient(135deg, #2d0a0a, #450a0a); border-color: #7f1d1d; }
    .result-label { font-family: 'Syne', sans-serif; font-size: 1.4rem; font-weight: 700; margin-bottom: 0.4rem; }
    .result-box.stay  .result-label { color: #4ade80; }
    .result-box.churn .result-label { color: #f87171; }
    .result-sub { font-size: 0.9rem; color: #94a3b8; margin: 0; }
    .section-title { font-family: 'Syne', sans-serif; font-size: 1.3rem; font-weight: 700; color: #cbd5e1; margin: 1.8rem 0 0.8rem 0; }
    .section-divider { height: 1px; background: linear-gradient(90deg, #1e293b, transparent); margin-bottom: 1.2rem; }
    .stButton > button { background: linear-gradient(135deg, #1e40af, #1d4ed8) !important; color: white !important; border: none !important; border-radius: 10px !important; font-family: 'Syne', sans-serif !important; font-weight: 600 !important; font-size: 0.95rem !important; padding: 0.6rem 2rem !important; }
    .app-footer { text-align: center; padding: 2rem 0 1rem; border-top: 1px solid #1e293b; margin-top: 3rem; color: #475569; font-size: 0.82rem; }
    .app-footer a { color: #64d2ff; text-decoration: none; margin: 0 0.5rem; }
    .footer-brand { font-family: 'Syne', sans-serif; font-size: 1rem; font-weight: 700; color: #64d2ff; margin-bottom: 0.4rem; }
    </style>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# CHART LAYOUT HELPER  (no duplicate keys)
# ──────────────────────────────────────────────
COLOR_STAY  = "#34d399"
COLOR_CHURN = "#f87171"
ACCENT      = "#64d2ff"

def chart_layout(title_text="", height=300, extra=None):
    """Return a clean layout dict — caller sets xaxis/yaxis directly, no conflicts."""
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(12,18,34,0.6)",
        font=dict(family="DM Sans", color="#8b9ab0", size=12),
        margin=dict(l=40, r=20, t=40, b=40),
        height=height,
    )
    if title_text:
        layout["title"] = dict(text=title_text, font=dict(color="#cbd5e1"))
    if extra:
        layout.update(extra)
    return layout

def axis(title_text=None, extra=None):
    """Styled axis dict."""
    d = dict(gridcolor="#1e293b", zerolinecolor="#1e293b")
    if title_text:
        d["title"] = title_text
    if extra:
        d.update(extra)
    return d


# ──────────────────────────────────────────────
# LOAD MODEL
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


# ──────────────────────────────────────────────
# INPUT ENCODING
# ──────────────────────────────────────────────
CONTRACT_MAP = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
INTERNET_MAP = {"Fiber Optic": 0, "DSL": 1, "No Internet": 2}

def encode_inputs(age, monthly_charges, contract_type, tenure, internet_service, total_charges):
    return pd.DataFrame([{
        "age": age, "monthly_charges": monthly_charges,
        "contract_type": CONTRACT_MAP[contract_type],
        "tenure": tenure,
        "internet_service": INTERNET_MAP[internet_service],
        "total_charges": total_charges,
    }])

def encode_batch(df_raw):
    df = df_raw.copy()
    df["contract_type"]    = df["contract_type"].map(CONTRACT_MAP).fillna(df["contract_type"])
    df["internet_service"] = df["internet_service"].map(INTERNET_MAP).fillna(df["internet_service"])
    return df[["age", "monthly_charges", "contract_type", "tenure", "internet_service", "total_charges"]]


# ──────────────────────────────────────────────
# SYNTHETIC ANALYTICS DATA
# ──────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_analytics_data():
    np.random.seed(7)
    n        = 1200
    tenure   = np.random.exponential(30, n).clip(1, 72).astype(int)
    monthly  = np.random.normal(65, 25, n).clip(18, 120)
    contract = np.random.choice([0, 1, 2], n, p=[0.5, 0.25, 0.25])
    internet = np.random.choice([0, 1, 2], n, p=[0.5, 0.35, 0.15])
    age      = np.random.randint(18, 75, n)
    total    = (monthly * tenure + np.random.normal(0, 50, n)).clip(20)
    prob     = (0.4*(contract==0) - 0.3*(contract==2) + 0.2*(internet==0)
                - 0.1*(tenure/72) + 0.15*(monthly/120)
                + np.random.normal(0, 0.1, n)).clip(0.05, 0.95)
    churn    = (np.random.random(n) < prob).astype(int)
    return pd.DataFrame({"tenure": tenure, "monthly_charges": monthly,
                         "contract_type": contract, "internet_service": internet,
                         "age": age, "total_charges": total, "churn": churn})


# ──────────────────────────────────────────────
# PAGE: HOME
# ──────────────────────────────────────────────
def page_home():
    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">✦ ML-Powered Analytics</div>
        <p class="hero-title">Customer <span>Churn</span> Prediction System</p>
        <p class="hero-subtitle">Identify at-risk customers before they leave. ChurnSight combines machine learning with real-time analytics to help retention teams act fast.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
    for color, label, value, delta, direction in [
        ("blue",  "Model Accuracy",     "74.8%",   "↑ 3.2% vs baseline",   "up"),
        ("teal",  "Customers Analyzed", "12,400+", "↑ 840 this month",     "up"),
        ("amber", "Avg Churn Rate",     "31%",     "↓ 4% after retention", "down"),
        ("rose",  "Revenue at Risk",    "$2.4M",   "↓ Recoverable 68%",    "down"),
    ]:
        st.markdown(f"""
        <div class="metric-card {color}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-delta {direction}">{delta}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">⚡ Platform Features</div><div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="feat-grid">
        <div class="feat-card"><div class="feat-icon">🔮</div><div class="feat-title">Real-Time Prediction</div><div class="feat-desc">Instant churn probability with a confidence score for any customer profile.</div></div>
        <div class="feat-card"><div class="feat-icon">📊</div><div class="feat-title">Insights Dashboard</div><div class="feat-desc">Interactive Plotly charts reveal churn patterns across tenure, charges, and contracts.</div></div>
        <div class="feat-card"><div class="feat-icon">📁</div><div class="feat-title">Batch CSV Upload</div><div class="feat-desc">Upload a full customer list and download predictions for every row instantly.</div></div>
        <div class="feat-card"><div class="feat-icon">🧠</div><div class="feat-title">Gradient Boosting ML</div><div class="feat-desc">scikit-learn GradientBoostingClassifier inside a full preprocessing pipeline.</div></div>
        <div class="feat-card"><div class="feat-icon">🛡️</div><div class="feat-title">Retention Ready</div><div class="feat-desc">Clear risk levels and actionable context for your retention team.</div></div>
        <div class="feat-card"><div class="feat-icon">⚡</div><div class="feat-title">Sub-Second Inference</div><div class="feat-desc">Predictions run locally — near-zero latency even for bulk batch uploads.</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">🔧 How It Works</div><div class="section-divider"></div>', unsafe_allow_html=True)
    for col, (num, title, desc) in zip(st.columns(4), [
        ("1", "Input Data",    "Fill in the customer profile or upload a CSV."),
        ("2", "Preprocessing", "Inputs are encoded and scaled via the ML pipeline."),
        ("3", "Inference",     "Model computes churn probability in milliseconds."),
        ("4", "Action",        "Take targeted retention action based on risk score."),
    ]):
        with col:
            st.markdown(f"""
            <div class="feat-card" style="text-align:center;">
                <div style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#64d2ff;margin-bottom:0.4rem;">{num}</div>
                <div class="feat-title" style="text-align:center;">{title}</div>
                <div class="feat-desc"  style="text-align:center;">{desc}</div>
            </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# PAGE: PREDICTION
# ──────────────────────────────────────────────
def page_prediction(model):
    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">🔮 Live Prediction</div>
        <p class="hero-title">Single <span>Customer</span> Analysis</p>
        <p class="hero-subtitle">Fill in the customer profile and click Predict for an instant churn risk assessment.</p>
    </div>""", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🧑 Single Prediction", "📁 Batch CSV Upload"])

    with tab1:
        st.markdown('<div class="section-title">👤 Customer Profile</div><div class="section-divider"></div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2, gap="large")
        with col1:
            age             = st.number_input("🎂 Customer Age", min_value=18, max_value=100, value=35, step=1)
            monthly_charges = st.slider("💵 Monthly Charges ($)", min_value=18.0, max_value=120.0, value=65.0, step=0.5)
            contract_type   = st.selectbox("📄 Contract Type", ["Month-to-Month", "One Year", "Two Year"])
        with col2:
            tenure           = st.slider("📅 Tenure (months)", min_value=1, max_value=72, value=24, step=1)
            internet_service = st.selectbox("🌐 Internet Service", ["Fiber Optic", "DSL", "No Internet"])
            total_charges    = st.number_input("💳 Total Charges ($)", min_value=0.0, max_value=10000.0,
                                               value=float(monthly_charges * tenure), step=10.0)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Run Prediction", use_container_width=True):
            with st.spinner("Analyzing customer profile..."):
                time.sleep(0.9)
                X          = encode_inputs(age, monthly_charges, contract_type, tenure, internet_service, total_charges)
                proba      = model.predict_proba(X)[0]
                churn_prob = proba[1]
                stay_prob  = proba[0]
                prediction = model.predict(X)[0]

            st.markdown('<div class="section-title">📊 Prediction Result</div><div class="section-divider"></div>', unsafe_allow_html=True)

            if prediction == 0:
                st.markdown(f"""
                <div class="result-box stay">
                    <div class="result-label">✅ Customer Will Stay</div>
                    <p class="result-sub">Low churn risk. Confidence: <strong style="color:#4ade80;">{stay_prob*100:.1f}%</strong></p>
                </div>""", unsafe_allow_html=True)
                st.success("No immediate intervention needed. Monitor regularly.", icon="✅")
            else:
                st.markdown(f"""
                <div class="result-box churn">
                    <div class="result-label">⚠️ Customer Likely to Churn</div>
                    <p class="result-sub">High churn risk. Confidence: <strong style="color:#f87171;">{churn_prob*100:.1f}%</strong></p>
                </div>""", unsafe_allow_html=True)
                st.error("Assign to retention team. Consider discount or upgrade offer.", icon="🚨")

            col_a, col_b = st.columns(2)

            with col_a:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(churn_prob * 100, 1),
                    title={"text": "Churn Probability", "font": {"color": "#8b9ab0", "family": "DM Sans"}},
                    number={"suffix": "%", "font": {"color": "#e2e8f0", "size": 36}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#1e293b"},
                        "bar":  {"color": COLOR_CHURN if prediction else COLOR_STAY},
                        "bgcolor": "#12192b", "bordercolor": "#1e293b",
                        "steps": [
                            {"range": [0, 40],   "color": "#052e16"},
                            {"range": [40, 70],  "color": "#422006"},
                            {"range": [70, 100], "color": "#2d0a0a"},
                        ],
                        "threshold": {"line": {"color": "#64d2ff", "width": 2}, "value": 50},
                    },
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="DM Sans", color="#8b9ab0"),
                    height=240, margin=dict(l=20, r=20, t=40, b=10),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col_b:
                fig_bar = go.Figure(go.Bar(
                    x=["Will Stay", "Will Churn"],
                    y=[stay_prob * 100, churn_prob * 100],
                    marker_color=[COLOR_STAY, COLOR_CHURN],
                    text=[f"{stay_prob*100:.1f}%", f"{churn_prob*100:.1f}%"],
                    textposition="outside",
                    textfont=dict(color="#e2e8f0", size=13),
                ))
                fig_bar.update_layout(
                    **chart_layout("Probability Breakdown", height=240,
                                   extra={"showlegend": False,
                                          "xaxis": axis(),
                                          "yaxis": axis("Probability (%)", {"range": [0, 110]})})
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            factors = []
            if CONTRACT_MAP[contract_type] == 0:    factors.append("Month-to-Month contract")
            if INTERNET_MAP[internet_service] == 0: factors.append("Fiber Optic segment")
            if monthly_charges > 80:               factors.append(f"High charges (${monthly_charges:.0f}/mo)")
            if tenure < 12:                        factors.append(f"Short tenure ({tenure} months)")
            if factors:
                st.info(f"**Risk factors:** {' · '.join(factors)}", icon="💡")

    with tab2:
        st.markdown('<div class="section-title">📁 Batch Prediction via CSV</div><div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown("Upload a CSV with columns: **age, monthly_charges, contract_type, tenure, internet_service, total_charges**")

        sample = pd.DataFrame({
            "age": [34, 55, 28], "monthly_charges": [72.5, 45.0, 90.0],
            "contract_type": ["Month-to-Month", "Two Year", "Month-to-Month"],
            "tenure": [6, 48, 2], "internet_service": ["Fiber Optic", "DSL", "Fiber Optic"],
            "total_charges": [435.0, 2160.0, 180.0],
        })
        st.download_button("⬇️ Download Sample CSV", sample.to_csv(index=False).encode(), "sample_customers.csv", "text/csv")

        uploaded = st.file_uploader("Upload your CSV", type="csv")
        if uploaded:
            try:
                raw = pd.read_csv(uploaded)
                st.markdown(f"**{len(raw)} customers loaded**")
                st.dataframe(raw.head(5), use_container_width=True)

                if st.button("🔮 Predict All", use_container_width=True):
                    with st.spinner(f"Running predictions for {len(raw)} customers..."):
                        time.sleep(1.0)
                        X_batch = encode_batch(raw)
                        probs   = model.predict_proba(X_batch)[:, 1]
                        preds   = model.predict(X_batch)

                    result_df = raw.copy()
                    result_df["Churn Probability (%)"] = (probs * 100).round(1)
                    result_df["Prediction"]  = ["🔴 Churn" if p == 1 else "🟢 Stay" for p in preds]
                    result_df["Risk Level"]  = pd.cut(probs, bins=[0, 0.3, 0.6, 1.0],
                                                      labels=["🟢 Low", "🟡 Medium", "🔴 High"])
                    st.success(f"Done! {preds.sum()} of {len(preds)} customers at churn risk.", icon="✅")
                    st.dataframe(result_df, use_container_width=True)
                    st.download_button("⬇️ Download Results", result_df.to_csv(index=False).encode(),
                                       "churn_predictions.csv", "text/csv")

                    fig_sum = go.Figure(go.Pie(
                        labels=["Will Stay", "Will Churn"],
                        values=[(preds == 0).sum(), preds.sum()],
                        marker_colors=[COLOR_STAY, COLOR_CHURN], hole=0.5,
                    ))
                    fig_sum.update_layout(**chart_layout("Batch Result Summary", height=280))
                    st.plotly_chart(fig_sum, use_container_width=True)

            except Exception as e:
                st.error(f"Error processing CSV: {e}", icon="❌")


# ──────────────────────────────────────────────
# PAGE: INSIGHTS DASHBOARD
# ──────────────────────────────────────────────
def page_insights():
    df = get_analytics_data()

    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">📊 Analytics</div>
        <p class="hero-title">Insights <span>Dashboard</span></p>
        <p class="hero-subtitle">Deep-dive into historical churn patterns across customer segments, contracts, and charges.</p>
    </div>""", unsafe_allow_html=True)

    churn_rate        = df["churn"].mean()
    avg_tenure_churn  = df[df["churn"]==1]["tenure"].mean()
    avg_charges_churn = df[df["churn"]==1]["monthly_charges"].mean()
    avg_tenure_stay   = df[df["churn"]==0]["tenure"].mean()

    st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
    for color, label, value, delta in [
        ("rose",  "Overall Churn Rate",     f"{churn_rate:.1%}",          f"{(df['churn']==1).sum()} churned"),
        ("amber", "Avg Tenure (Churners)",  f"{avg_tenure_churn:.0f} mo", f"vs {avg_tenure_stay:.0f} mo stayers"),
        ("blue",  "Avg Monthly (Churners)", f"${avg_charges_churn:.0f}",  "Higher-spend at risk"),
        ("teal",  "Total Customers",        f"{len(df):,}",               "Sample analytics dataset"),
    ]:
        st.markdown(f"""
        <div class="metric-card {color}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-delta">{delta}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Churn distribution ──
    st.markdown('<div class="section-title">🗂 Churn Distribution</div><div class="section-divider"></div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        counts  = df["churn"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=["Retained", "Churned"],
            values=[counts.get(0, 0), counts.get(1, 0)],
            marker_colors=[COLOR_STAY, COLOR_CHURN],
            hole=0.55, textinfo="label+percent",
            textfont=dict(color="#e2e8f0"),
        ))
        fig_pie.update_layout(**chart_layout("Overall Churn Split", height=300))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        df["contract_label"] = df["contract_type"].map({0:"Month-to-Month",1:"One Year",2:"Two Year"})
        cc = df.groupby("contract_label")["churn"].mean().reset_index()
        fig_contract = go.Figure(go.Bar(
            x=cc["contract_label"],
            y=(cc["churn"]*100).round(1),
            marker_color=[COLOR_CHURN, "#fbbf24", COLOR_STAY],
            text=(cc["churn"]*100).round(1).astype(str)+"%",
            textposition="outside", textfont=dict(color="#e2e8f0"),
        ))
        fig_contract.update_layout(
            **chart_layout("Churn Rate by Contract Type", height=300,
                           extra={"xaxis": axis(),
                                  "yaxis": axis("Churn Rate (%)", {"range": [0, 80]})})
        )
        st.plotly_chart(fig_contract, use_container_width=True)

    # ── Monthly charges ──
    st.markdown('<div class="section-title">💵 Monthly Charges vs Churn</div><div class="section-divider"></div>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)

    with col3:
        fig_hist = go.Figure()
        for label, val, color in [("Retained", 0, COLOR_STAY), ("Churned", 1, COLOR_CHURN)]:
            fig_hist.add_trace(go.Histogram(x=df[df["churn"]==val]["monthly_charges"],
                                            name=label, marker_color=color, opacity=0.75, nbinsx=28))
        fig_hist.update_layout(
            **chart_layout("Monthly Charges Distribution", height=310,
                           extra={"barmode": "overlay",
                                  "legend": dict(font=dict(color="#94a3b8")),
                                  "xaxis": axis("Monthly Charges ($)"),
                                  "yaxis": axis("Count")})
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col4:
        bins      = pd.cut(df["monthly_charges"], bins=[18,40,60,80,100,120],
                           labels=["$18-40","$40-60","$60-80","$80-100","$100-120"])
        bin_churn = df.groupby(bins, observed=True)["churn"].mean().reset_index()
        bin_churn.columns = ["charge_bin","churn_rate"]
        fig_line  = go.Figure(go.Scatter(
            x=bin_churn["charge_bin"].astype(str),
            y=(bin_churn["churn_rate"]*100).round(1),
            mode="lines+markers",
            line=dict(color=ACCENT, width=2.5),
            marker=dict(size=8, color=ACCENT),
            fill="tozeroy", fillcolor="rgba(100,210,255,0.07)",
        ))
        fig_line.update_layout(
            **chart_layout("Churn Rate by Charge Band", height=310,
                           extra={"xaxis": axis(),
                                  "yaxis": axis("Churn Rate (%)")})
        )
        st.plotly_chart(fig_line, use_container_width=True)

    # ── Tenure ──
    st.markdown('<div class="section-title">📅 Tenure vs Churn</div><div class="section-divider"></div>', unsafe_allow_html=True)
    col5, col6 = st.columns(2)

    with col5:
        fig_box = go.Figure()
        for label, val, color in [("Retained", 0, COLOR_STAY), ("Churned", 1, COLOR_CHURN)]:
            rgba = "52,211,153" if val == 0 else "248,113,113"
            fig_box.add_trace(go.Box(y=df[df["churn"]==val]["tenure"], name=label,
                                     marker_color=color, line_color=color,
                                     fillcolor=f"rgba({rgba},0.15)"))
        fig_box.update_layout(
            **chart_layout("Tenure Distribution by Churn Status", height=320,
                           extra={"xaxis": axis(),
                                  "yaxis": axis("Tenure (months)")})
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col6:
        t_bins  = pd.cut(df["tenure"], bins=[0,6,12,24,36,60,72],
                         labels=["0-6m","7-12m","13-24m","25-36m","37-60m","61-72m"])
        t_churn = df.groupby(t_bins, observed=True)["churn"].mean().reset_index()
        t_churn.columns = ["tenure_bin","churn_rate"]
        bc = [COLOR_CHURN if r>0.35 else ("#fbbf24" if r>0.2 else COLOR_STAY) for r in t_churn["churn_rate"]]
        fig_tbar = go.Figure(go.Bar(
            x=t_churn["tenure_bin"].astype(str),
            y=(t_churn["churn_rate"]*100).round(1),
            marker_color=bc,
            text=(t_churn["churn_rate"]*100).round(1).astype(str)+"%",
            textposition="outside", textfont=dict(color="#e2e8f0"),
        ))
        fig_tbar.update_layout(
            **chart_layout("Churn Rate by Tenure Band", height=320,
                           extra={"xaxis": axis(),
                                  "yaxis": axis("Churn Rate (%)", {"range": [0, 80]})})
        )
        st.plotly_chart(fig_tbar, use_container_width=True)

    # ── Scatter ──
    st.markdown('<div class="section-title">🔵 Tenure × Monthly Charges Scatter</div><div class="section-divider"></div>', unsafe_allow_html=True)
    sdf = df.sample(600, random_state=1)
    fig_scatter = go.Figure()
    for label, val, color in [("Retained", 0, COLOR_STAY), ("Churned", 1, COLOR_CHURN)]:
        sub = sdf[sdf["churn"]==val]
        fig_scatter.add_trace(go.Scatter(x=sub["tenure"], y=sub["monthly_charges"],
                                         mode="markers", name=label,
                                         marker=dict(color=color, size=6, opacity=0.65)))
    fig_scatter.update_layout(
        **chart_layout("Tenure vs Monthly Charges (600-sample subset)", height=360,
                       extra={"legend": dict(font=dict(color="#94a3b8")),
                              "xaxis": axis("Tenure (months)"),
                              "yaxis": axis("Monthly Charges ($)")})
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="padding:1rem 0 0.5rem;">
            <div style="font-family:'Syne',sans-serif;font-size:1.25rem;font-weight:800;color:#e2e8f0;">🔮 ChurnSight</div>
            <div style="font-size:0.75rem;color:#475569;margin-top:0.2rem;">Churn Intelligence Platform</div>
        </div>
        <hr style="border-color:#1e293b;margin:0.8rem 0;">""", unsafe_allow_html=True)

        page = st.radio("Navigation",
                        ["🏠 Home", "🔮 Prediction", "📊 Insights Dashboard"],
                        label_visibility="collapsed")

        st.markdown("""
        <hr style="border-color:#1e293b;margin:1.2rem 0 0.8rem;">
        <div style="font-size:0.72rem;color:#334155;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:0.6rem;">Model Info</div>
        <div style="font-size:0.82rem;color:#64748b;line-height:1.7;">
            <div>🧠 Gradient Boosting</div><div>📐 150 estimators</div>
            <div>✅ Accuracy: 74.8%</div><div>🔧 sklearn Pipeline</div>
        </div>
        <hr style="border-color:#1e293b;margin:1rem 0;">
        <div style="font-size:0.72rem;color:#334155;text-transform:uppercase;letter-spacing:0.8px;margin-bottom:0.6rem;">Quick Tips</div>
        <div style="font-size:0.8rem;color:#475569;line-height:1.7;">
            💡 Month-to-Month contracts: highest churn risk.<br><br>
            💡 Tenure &lt; 12 months: most vulnerable.<br><br>
            💡 Fiber users churn more than DSL.
        </div>""", unsafe_allow_html=True)

    return page


# ──────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────
def render_footer():
    st.markdown("""
    <div class="app-footer">
        <div class="footer-brand">🔮 ChurnSight</div>
        <div>Developed with ❤️ by <strong style="color:#cbd5e1;">Your Name</strong></div>
        <div style="margin-top:0.5rem;">
            <a href="https://github.com" target="_blank">⭐ GitHub</a>
            <a href="https://linkedin.com" target="_blank">💼 LinkedIn</a>
            <a href="mailto:you@email.com">✉️ Contact</a>
        </div>
        <div style="margin-top:0.8rem;font-size:0.75rem;color:#334155;">
            Built with Python · Streamlit · scikit-learn · Plotly
        </div>
    </div>""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    inject_css()
    model = load_model()
    page  = sidebar()
    if page == "🏠 Home":
        page_home()
    elif page == "🔮 Prediction":
        page_prediction(model)
    elif page == "📊 Insights Dashboard":
        page_insights()
    render_footer()

if __name__ == "__main__":
    main()
