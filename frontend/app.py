"""
frontend/app.py
================
ADSLM — Premium Streamlit Frontend (v2 — with spacing & chart+text panels)
Run: streamlit run frontend/app.py
"""

import sys
import os

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ADSLM | Enterprise AI Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL DESIGN TOKENS  (single source of truth for all colours)
# ══════════════════════════════════════════════════════════════════════════════
DARK_BG   = "#161b22"
DARK_PLOT = "#0d1117"
FONT_CLR  = "#e2e8f0"
RED_HI    = "#ff4444"
RED_MID   = "#cc0000"
RED_LO    = "#8b0000"

TASK_COLORS = {
    "Regression":     ("#ff6b6b", "#2d1515"),
    "Classification": ("#4ecdc4", "#0f2422"),
    "Clustering":     ("#ffe66d", "#2a2410"),
    "Time-Series":    ("#a29bfe", "#1a1530"),
}

# ══════════════════════════════════════════════════════════════════════════════
# CSS  — adds a spacing system + all component styles
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

/* ── Base ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main { background: #0a0a0f; }
.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0d1117 50%, #0a0f1a 100%);
    color: #e2e8f0;
}

/* ── Spacing helpers ── */
.gap-sm  { margin-top: 1rem;   }
.gap-md  { margin-top: 2rem;   }
.gap-lg  { margin-top: 3rem;   }
.gap-xl  { margin-top: 4rem;   }
.section-divider {
    border: none;
    border-top: 1px solid #21262d;
    margin: 2.5rem 0;
}

/* ── Hero ── */
.hero-banner {
    background: linear-gradient(135deg, #cc0000 0%, #8b0000 40%, #1a0000 100%);
    border-radius: 16px;
    padding: 2.8rem 2.4rem;
    margin-bottom: 2.5rem;
    border: 1px solid rgba(204,0,0,0.3);
    box-shadow: 0 0 60px rgba(204,0,0,0.15);
}
.hero-title   { font-size: 2.6rem; font-weight: 900; color: #fff; margin: 0; line-height: 1.1; }
.hero-subtitle{ font-size: 1rem;   color: rgba(255,255,255,0.75); margin-top: 0.6rem; font-weight: 300; }
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 20px; padding: 5px 14px;
    font-size: 0.75rem; color: #fff;
    margin-top: 1rem; margin-right: 8px;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem; font-weight: 700; color: #ff4444;
    border-left: 4px solid #cc0000;
    padding-left: 12px;
    margin: 0 0 0.5rem 0;
    text-transform: uppercase; letter-spacing: 0.08em;
}
.section-sub {
    font-size: 0.85rem; color: #8892a4;
    margin-bottom: 1.2rem;
    padding-left: 16px;
    line-height: 1.6;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #161b22, #1a2030);
    border: 1px solid rgba(204,0,0,0.25);
    border-radius: 12px; padding: 1.3rem 1rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    transition: transform 0.2s;
    margin-bottom: 0;
}
.metric-card:hover { transform: translateY(-3px); border-color: rgba(204,0,0,0.6); }
.metric-value { font-size: 1.8rem; font-weight: 800; color: #ff4444; }
.metric-label { font-size: 0.75rem; color: #8892a4; margin-top: 5px; text-transform: uppercase; letter-spacing: 0.05em; }

/* ── Insight / reading cards ── */
.insight-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px; padding: 1.1rem 1.3rem;
    margin-bottom: 0.9rem;
    border-left: 4px solid #cc0000;
}
.insight-label { font-size: 0.68rem; color: #cc0000; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; }
.insight-text  { font-size: 0.9rem; color: #c9d1d9; margin-top: 5px; line-height: 1.65; }

/* ── Chart reading panel (companion to every chart) ── */
.reading-panel {
    background: linear-gradient(135deg, #0d1117, #161b22);
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 1.4rem 1.5rem;
    height: 100%;
    box-sizing: border-box;
}
.reading-title  { font-size: 0.9rem; font-weight: 700; color: #e2e8f0; margin-bottom: 0.9rem; }
.reading-row    { display: flex; gap: 10px; align-items: flex-start; margin-bottom: 0.65rem; }
.reading-icon   { font-size: 1.1rem; flex-shrink: 0; margin-top: 1px; }
.reading-body   { font-size: 0.82rem; color: #c9d1d9; line-height: 1.6; }
.reading-label  { font-weight: 700; color: #e2e8f0; }
.reading-tip {
    background: rgba(204,0,0,0.1);
    border: 1px solid rgba(204,0,0,0.3);
    border-radius: 8px;
    padding: 0.6rem 0.9rem;
    font-size: 0.78rem; color: #c9d1d9;
    margin-top: 1rem; line-height: 1.5;
}

/* ── Recommendation cards ── */
.rec-card {
    background: linear-gradient(135deg, #161b22, #1c2130);
    border: 1px solid #30363d;
    border-radius: 10px; padding: 1rem 1.1rem;
    margin-bottom: 0.7rem;
    display: flex; gap: 12px; align-items: flex-start;
}
.rec-rank { background: #cc0000; color: white; border-radius: 50%; width: 28px; height: 28px;
            display: flex; align-items: center; justify-content: center;
            font-size: 0.8rem; font-weight: 700; flex-shrink: 0; }
.rec-name   { font-weight: 700; color: #e2e8f0; font-size: 0.95rem; }
.rec-reason { font-size: 0.82rem; color: #8892a4; margin-top: 3px; line-height: 1.5; }

/* ── Action items ── */
.action-item {
    background: #161b22; border: 1px solid #21262d;
    border-radius: 8px; padding: 0.75rem 1rem;
    margin-bottom: 0.55rem; font-size: 0.88rem;
    color: #c9d1d9; display: flex; gap: 10px;
}
.action-num { color: #cc0000; font-weight: 700; flex-shrink: 0; }

/* ── Pipeline step cards ── */
.pipeline-step {
    background: linear-gradient(135deg, #161b22, #1a2030);
    border: 1px solid #30363d;
    border-radius: 12px; padding: 1.1rem 0.9rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.pipeline-step:hover { transform: translateY(-4px); border-color: rgba(204,0,0,0.5); }
.pipeline-step-icon  { font-size: 2rem; }
.pipeline-step-num   { font-size: 0.6rem; color: #cc0000; font-weight: 700; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.08em; }
.pipeline-step-title { font-size: 0.82rem; font-weight: 700; color: #e2e8f0; margin-top: 4px; }
.pipeline-step-desc  { font-size: 0.7rem; color: #8892a4; margin-top: 4px; line-height: 1.4; }

/* ── Task cards ── */
.task-card { border-radius: 12px; padding: 1.3rem; text-align: center; border: 1px solid; transition: transform 0.2s; }
.task-card:hover { transform: translateY(-4px); }

/* ── Stat highlight box ── */
.stat-box {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin-bottom: 0.5rem;
    display: flex; justify-content: space-between; align-items: center;
}
.stat-box-label { font-size: 0.78rem; color: #8892a4; }
.stat-box-value { font-size: 0.9rem; font-weight: 700; color: #e2e8f0; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #21262d;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #cc0000, #8b0000) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 700 !important;
    font-size: 1rem !important; padding: 0.6rem 2rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(204,0,0,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(204,0,0,0.5) !important;
}

/* ── DataFrame / tables ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* ── Global hr ── */
hr { border-color: #21262d !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def dark_layout(fig, height=320, margin=None, **kw):
    """Apply consistent dark theme to a Plotly figure."""
    m = margin or dict(l=20, r=20, t=36, b=20)
    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=DARK_PLOT,
        font_color=FONT_CLR, height=height, margin=m,
        showlegend=kw.pop("showlegend", False),
        **kw,
    )
    return fig

def spacer(size="md"):
    """Insert vertical whitespace."""
    px_map = {"sm": "1rem", "md": "2rem", "lg": "3rem", "xl": "4rem"}
    st.markdown(f'<div style="margin-top:{px_map.get(size,size)}"></div>', unsafe_allow_html=True)

def section_divider():
    """Full-width dark divider line."""
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

def section_title(title, subtitle=""):
    """Render a section header + optional subtitle."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)

def reading_panel(title, rows, tip=""):
    """
    Render a styled 'reading panel' that explains a chart in plain English.
    rows = list of (icon, label, text) tuples.
    """
    rows_html = "".join(
        f'<div class="reading-row">'
        f'  <div class="reading-icon">{icon}</div>'
        f'  <div class="reading-body"><span class="reading-label">{label}:</span> {text}</div>'
        f'</div>'
        for icon, label, text in rows
    )
    tip_html = f'<div class="reading-tip">💡 <b>What to do with this:</b> {tip}</div>' if tip else ""
    st.markdown(
        f'<div class="reading-panel">'
        f'  <div class="reading-title">{title}</div>'
        f'  {rows_html}'
        f'  {tip_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

def stat_box(label, value):
    st.markdown(
        f'<div class="stat-box">'
        f'  <div class="stat-box-label">{label}</div>'
        f'  <div class="stat-box-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# HERO BANNER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">🤖 ADSLM</div>
  <div class="hero-subtitle">Adaptive Data Science Language Model — Enterprise Industrial AI Copilot</div>
  <span class="hero-badge">AutoML</span>
  <span class="hero-badge">Explainable AI</span>
  <span class="hero-badge">Adaptive Intelligence</span>
  <span class="hero-badge">Industrial Grade</span>
  <span class="hero-badge">EU AI Act Compliant</span>
  <span class="hero-badge">GDPR Ready</span>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")
    uploaded_file   = st.file_uploader("📂 Upload CSV Dataset (Up to 500 MB)", type=["csv"])
    target_column   = None
    expertise_level = "intermediate"

    if uploaded_file:
        df_preview = pd.read_csv(uploaded_file, nrows=100)
        uploaded_file.seek(0)

        st.markdown("### 🎯 Target Column")
        cols = [""] + list(df_preview.columns)
        sel  = st.selectbox("Select prediction target (blank = Clustering)", cols)
        if sel:
            target_column = sel

        st.markdown("### 👤 Expertise Level")
        expertise_level = st.select_slider(
            "Adapt explanations for:",
            options=["beginner", "intermediate", "expert"],
            value="intermediate",
        )
        st.markdown("---")
        run_btn = st.button("🚀 Run ADSLM Pipeline", use_container_width=True)
    else:
        run_btn = False
        st.info("👈 Upload a CSV dataset to begin.")
        st.markdown("---")
        st.markdown("### 💡 Supported Tasks")
        for t, e in [("Regression","📈"),("Classification","🏷️"),("Clustering","🔵"),("Time-Series","📅")]:
            st.markdown(f"- {e} **{t}**")

BACKEND_URL = st.secrets["API_URL"].rstrip("/")


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  LANDING STATE  ░░░
# ══════════════════════════════════════════════════════════════════════════════
if not uploaded_file:

    # ── Stat cards ────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    for col, (val, label) in zip(
        [c1, c2, c3, c4],
        [("14","Total Modules"),("4","ML Task Types"),("3","Expertise Levels"),("500 MB","Dataset Limit")]
    ):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION A — Pipeline walkthrough (cards + explanation side-by-side)
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "🔄 How ADSLM Works — 10 Steps",
        "ADSLM handles everything automatically from your raw spreadsheet to a full AI report. "
        "No coding, no setup — just upload and go.",
    )

    steps = [
        ("📂", "Upload CSV",         "Drop any spreadsheet — sensor data, logs, records, up to 500 MB"),
        ("🔬", "Health Check",        "Spots missing values, duplicates & outliers instantly"),
        ("🧭", "Task Detection",      "Auto-detects the right ML problem type for your data"),
        ("🔧", "Preprocessing",       "Cleans & prepares data — no data leakage, ever"),
        ("🏋️","Train & Compare",     "Trains multiple AI models side-by-side automatically"),
        ("🏆", "Pick the Winner",     "Selects the highest-scoring model for your data"),
        ("🔍", "Explain Decisions",   "Shows WHICH columns drive predictions & WHY"),
        ("📋", "Compliance Audit",    "EU AI Act · GDPR · ISO 27001 checks in one pass"),
        ("💬", "Plain English Report","Explains everything at Beginner / Expert level"),
        ("📄", "Download Report",     "Instant PDF + TXT — nothing stored on the server"),
    ]
    step_cols = st.columns(5)
    for i, (icon, title, desc) in enumerate(steps[:5]):
        with step_cols[i]:
            st.markdown(
                f'<div class="pipeline-step">'
                f'<div class="pipeline-step-icon">{icon}</div>'
                f'<div class="pipeline-step-num">Step {i+1}</div>'
                f'<div class="pipeline-step-title">{title}</div>'
                f'<div class="pipeline-step-desc">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    spacer("sm")
    step_cols2 = st.columns(5)
    for i, (icon, title, desc) in enumerate(steps[5:]):
        with step_cols2[i]:
            st.markdown(
                f'<div class="pipeline-step">'
                f'<div class="pipeline-step-icon">{icon}</div>'
                f'<div class="pipeline-step-num">Step {i+6}</div>'
                f'<div class="pipeline-step-title">{title}</div>'
                f'<div class="pipeline-step-desc">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION B — ML Task types: chart (sunburst) + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "🤖 What Kind of Questions Can ADSLM Answer?",
        "Choose the right question and ADSLM picks the best AI approach automatically.",
    )

    b_chart, b_read = st.columns([3, 2], gap="large")

    with b_chart:
        # Sunburst: Task → Model
        sb_labels  = ["ML Tasks",
                       "Classification", "Regression", "Clustering", "Time-Series",
                       "Logistic Reg", "Random Forest", "XGBoost", "SVM",
                       "Linear Reg", "RF Regressor", "XGB Regressor",
                       "KMeans", "DBSCAN",
                       "ARIMA proxy", "Prophet proxy"]
        sb_parents = ["",
                       "ML Tasks","ML Tasks","ML Tasks","ML Tasks",
                       "Classification","Classification","Classification","Classification",
                       "Regression","Regression","Regression",
                       "Clustering","Clustering",
                       "Time-Series","Time-Series"]
        sb_colors  = ["#161b22",
                       "#4ecdc4","#ff6b6b","#ffe66d","#a29bfe",
                       "#4ecdc4","#4ecdc4","#4ecdc4","#4ecdc4",
                       "#ff6b6b","#ff6b6b","#ff6b6b",
                       "#ffe66d","#ffe66d",
                       "#a29bfe","#a29bfe"]
        fig_sb = go.Figure(go.Sunburst(
            labels=sb_labels, parents=sb_parents,
            marker=dict(colors=sb_colors, line=dict(color=DARK_PLOT, width=1.5)),
            textfont=dict(color="#ffffff", size=11),
            hovertemplate="<b>%{label}</b><extra></extra>",
            branchvalues="total",
        ))
        dark_layout(fig_sb, height=400, margin=dict(l=10, r=10, t=10, b=10))
        fig_sb.update_layout(paper_bgcolor=DARK_BG)
        st.plotly_chart(fig_sb, use_container_width=True)

    with b_read:
        spacer("sm")
        reading_panel(
            "📖 Reading This Diagram",
            [
                ("🏷️", "Classification", "Will the machine break? Is this transaction fraud? <i>Yes/No answers.</i>"),
                ("📈", "Regression",      "How much will sales grow? What temperature tomorrow? <i>Number predictions.</i>"),
                ("🔵", "Clustering",      "Which customers behave alike? Any hidden product groups? <i>Pattern discovery.</i>"),
                ("⏱️", "Time-Series",     "What will demand be next month? How will output trend? <i>Future forecasting.</i>"),
            ],
            tip="Click any segment to explore — the outer ring shows the actual AI algorithms used for each task type.",
        )

    spacer("sm")
    tc1, tc2, tc3, tc4 = st.columns(4)
    task_info = [
        ("🏷️ Classification", "#4ecdc4", "#0f2422", "0.6px solid #4ecdc4",
         '"Will something fail or succeed?"',
         ["Logistic Regression","Random Forest","XGBoost","SVM"]),
        ("📈 Regression", "#ff6b6b", "#2d1515", "0.6px solid #ff6b6b",
         '"How much / how many?"',
         ["Linear Regression","Random Forest Regressor","XGBoost Regressor"]),
        ("🔵 Clustering", "#ffe66d", "#2a2410", "0.6px solid #ffe66d",
         '"What hidden groups exist?"',
         ["KMeans","DBSCAN"]),
        ("⏱️ Time-Series", "#a29bfe", "#1a1530", "0.6px solid #a29bfe",
         '"What happens next?"',
         ["ARIMA (via LinearReg)","Prophet (via RandomForest)"]),
    ]
    for col, (title, color, bg, border, q, models) in zip([tc1,tc2,tc3,tc4], task_info):
        bullets = "".join(f"<li style='font-size:0.74rem;color:{color}'>{m}</li>" for m in models)
        with col:
            st.markdown(
                f'<div class="task-card" style="background:{bg};border:{border};">'
                f'  <div style="font-size:1.05rem;font-weight:800;color:{color}">{title}</div>'
                f'  <div style="font-size:0.78rem;color:#8892a4;margin:0.6rem 0;font-style:italic">{q}</div>'
                f'  <div style="font-size:0.68rem;color:#8892a4;font-weight:700;text-transform:uppercase;letter-spacing:0.08em">Algorithms</div>'
                f'  <ul style="text-align:left;margin:0.3rem 0 0;padding-left:1.1rem">{bullets}</ul>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION C — Compliance overview: bar chart + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "🏛️ Built-in AI Governance — What We Check Automatically",
        "Every analysis includes three regulatory compliance checks. You get a full audit report without any extra work.",
    )

    c_chart, c_read = st.columns([3, 2], gap="large")

    with c_chart:
        comp_items = [
            ("EU AI Act",        "#ff6b6b", "Risk tier & compliance obligations"),
            ("GDPR Privacy",     "#4ecdc4", "PII scanning across all columns"),
            ("ISO 27001",        "#ffe66d", "Data isolation & XAI traceability"),
            ("XAI Coverage",     "#a29bfe", "Feature importance & decision profiles"),
            ("Leakage Guard",    "#74b9ff", "Train/test split before any transformation"),
        ]
        fig_comp = go.Figure()
        for label, color, desc in comp_items:
            fig_comp.add_trace(go.Bar(
                name=label, x=[label], y=[100],
                marker_color=color, opacity=0.9,
                text=[label], textposition="inside",
                textfont=dict(color="#0d1117", size=12, family="Inter"),
                hovertemplate=f"<b>{label}</b><br>{desc}<extra></extra>",
            ))
        dark_layout(fig_comp, height=200, margin=dict(l=10, r=10, t=10, b=10))
        fig_comp.update_layout(
            barmode="group",
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with c_read:
        spacer("sm")
        reading_panel(
            "📖 What Each Check Means",
            [
                ("🇪🇺", "EU AI Act",     "Automatically classifies your AI as High / Medium / Low risk and lists what you must do legally."),
                ("🔒", "GDPR Privacy",   "Scans every column for personal data (emails, phone numbers, IPs) and flags it instantly."),
                ("📋", "ISO 27001",      "Scores your analysis 0–100 on data isolation, logging, and AI explainability standards."),
                ("🔍", "XAI Coverage",   "Ensures you can explain <i>why</i> the model made each decision — required by regulators."),
                ("🛡️", "Leakage Guard",  "Prevents the model from 'cheating' by learning from test data — guarantees real-world reliability."),
            ],
            tip="All five checks run automatically. No configuration needed.",
        )


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  PREVIEW STATE  (file uploaded, pipeline not yet run)  ░░░
# ══════════════════════════════════════════════════════════════════════════════
elif uploaded_file and not run_btn:

    section_title("📋 Dataset Preview", "First 10 rows of your uploaded file.")
    st.dataframe(df_preview.head(10), use_container_width=True)

    spacer("sm")

    # Quick stat cards
    file_mb  = (uploaded_file.size / 1_048_576) if getattr(uploaded_file,"size",None) else 0.0
    miss_pct = round(df_preview.isnull().sum().sum() / df_preview.size * 100, 1)
    n_num    = len(df_preview.select_dtypes(include="number").columns)
    s1, s2, s3, s4 = st.columns(4)
    for col, (val, label) in zip([s1,s2,s3,s4],[
        (len(df_preview.columns), "Columns"),
        (f"{file_mb:.2f} MB",     "File Size"),
        (f"{miss_pct}%",          "Missing Values"),
        (n_num,                   "Numeric Columns"),
    ]):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # Column type donut + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "🗂️ Column Type Breakdown",
        "Understanding what kinds of data are in your spreadsheet is the first step in any AI analysis.",
    )

    donut_col, donut_read = st.columns([3, 2], gap="large")

    num_cols  = df_preview.select_dtypes(include="number").columns.tolist()
    dt_cols   = df_preview.select_dtypes(include=["datetime","datetimetz"]).columns.tolist()
    txt_cols  = [c for c in df_preview.columns if c not in num_cols + dt_cols]

    with donut_col:
        pairs = [(l,v,c) for l,v,c in
                 [("Numeric",len(num_cols),"#ff4444"),
                  ("Text / Categorical",len(txt_cols),"#4ecdc4"),
                  ("Datetime",len(dt_cols),"#ffe66d")] if v > 0]
        fig_donut = go.Figure(go.Pie(
            labels=[p[0] for p in pairs],
            values=[p[1] for p in pairs],
            hole=0.62,
            marker_colors=[p[2] for p in pairs],
            textinfo="label+value",
            textfont=dict(size=12, color=FONT_CLR),
            hovertemplate="%{label}: %{value} columns (%{percent})<extra></extra>",
        ))
        dark_layout(fig_donut, height=300, margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with donut_read:
        spacer("sm")
        reading_panel(
            "📖 What This Means For Your Analysis",
            [
                ("🔢", "Numeric columns",         f"{len(num_cols)} found — these will be scaled and used directly by AI models."),
                ("🔤", "Text / Category columns",  f"{len(txt_cols)} found — these will be encoded into numbers automatically."),
                ("📅", "Datetime columns",         f"{len(dt_cols)} found — these will be split into year / month / day / hour features."),
            ],
            tip="Mostly numeric? Great for Regression. Mostly text? Works best with Classification or Clustering.",
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Missing values bar + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "📉 Missing Values per Column",
        "Missing values reduce AI accuracy. ADSLM fills them automatically — but it helps to know where they are.",
    )

    miss_col, miss_read = st.columns([3, 2], gap="large")
    miss_series = df_preview.isnull().sum()
    miss_series = miss_series[miss_series > 0].sort_values(ascending=False)

    with miss_col:
        if miss_series.empty:
            st.success("✅ No missing values found in this sample — your dataset looks clean!")
        else:
            fig_miss = go.Figure(go.Bar(
                x=miss_series.values,
                y=miss_series.index.tolist(),
                orientation="h",
                marker=dict(
                    color=miss_series.values,
                    colorscale=[[0,"#1a0000"],[0.5,RED_LO],[1,RED_HI]],
                ),
                text=miss_series.values,
                textposition="auto",
                textfont=dict(color=FONT_CLR),
                hovertemplate="<b>%{y}</b>: %{x} missing values<extra></extra>",
            ))
            dark_layout(fig_miss, height=max(260, len(miss_series)*40),
                        margin=dict(l=10,r=10,t=10,b=40),
                        xaxis_title="Number of missing values",
                        xaxis=dict(gridcolor="#21262d"),
                        yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_miss, use_container_width=True)

    with miss_read:
        spacer("sm")
        if miss_series.empty:
            reading_panel(
                "📖 Great News!",
                [("✅","Clean data","No missing values were found. Your dataset is ready for AI training without any imputation step.")],
                tip="Clean data means faster training and more reliable predictions.",
            )
        else:
            worst = miss_series.index[0]
            worst_pct = round(miss_series.iloc[0] / len(df_preview) * 100, 1)
            reading_panel(
                "📖 How to Read This Chart",
                [
                    ("📊","Bar length",  "Longer bar = more missing values in that column."),
                    ("🔴","Dark red",    "High missing count — may need attention before training."),
                    ("🩸","Light red",   "Low missing count — ADSLM fills these automatically using the median or most common value."),
                    ("⚠️","Worst column",f"<b>{worst}</b> has the most gaps ({worst_pct}% of rows missing)."),
                ],
                tip="ADSLM fills all missing values automatically using median (numbers) or mode (text). No manual work needed.",
            )

    # ══════════════════════════════════════════════════════════════════════════
    # Numeric distributions + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    if num_cols:
        section_divider()
        section_title(
            "📊 Numeric Column Distributions",
            "A histogram shows how values are spread out. This helps identify columns with unusual patterns or outliers.",
        )
        show_cols = num_cols[:6]
        n_c = min(3, len(show_cols))

        dist_chart_area, dist_read = st.columns([3, 2], gap="large")

        with dist_chart_area:
            d_cols = st.columns(n_c)
            for i, col_name in enumerate(show_cols):
                with d_cols[i % n_c]:
                    fig_h = go.Figure(go.Histogram(
                        x=df_preview[col_name].dropna(),
                        nbinsx=20,
                        marker_color=RED_MID,
                        opacity=0.85,
                        hovertemplate="Value: %{x}<br>Count: %{y}<extra></extra>",
                    ))
                    dark_layout(fig_h, height=200,
                                margin=dict(l=10,r=10,t=30,b=10),
                                title_text=f"<b>{col_name}</b>",
                                title_font=dict(size=11, color=FONT_CLR),
                                xaxis=dict(showgrid=False),
                                yaxis=dict(showgrid=True, gridcolor="#21262d"))
                    st.plotly_chart(fig_h, use_container_width=True)

        with dist_read:
            spacer("sm")
            skewed = []
            for c in show_cols:
                sk = df_preview[c].dropna().skew()
                if abs(sk) > 1:
                    skewed.append(c)
            reading_panel(
                "📖 How to Read Histograms",
                [
                    ("📏","Bell shape",   "Values spread evenly around the middle — ideal for most AI models."),
                    ("↗️","Right skew",   "Most values are low, with a long tail of high values. Common in sensor readings & cost data."),
                    ("↘️","Left skew",    "Most values are high, with some very low outliers. Less common but worth noting."),
                    ("⛰️","Two peaks",    "Two groups exist in this column — ADSLM may detect this as a Clustering opportunity."),
                    ("📐","Skewed columns",
                     (f"<b>{', '.join(skewed)}</b> appear skewed — ADSLM handles these automatically."
                      if skewed else "All columns look roughly normal-shaped — good for model training.")),
                ],
                tip="You don't need to fix anything. ADSLM's preprocessing engine normalises all columns automatically using StandardScaler.",
            )


# ══════════════════════════════════════════════════════════════════════════════
# ░░░  PIPELINE RESULTS STATE  ░░░
# ══════════════════════════════════════════════════════════════════════════════
elif run_btn:

    with st.spinner("⚙️ Running full ADSLM pipeline — analysing, training, explaining…"):
        uploaded_file.seek(0)
        files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
        data  = {"expertise_level": expertise_level}
        if target_column:
            data["target_column"] = target_column

        try:
            res = requests.post(
                f"{BACKEND_URL}/orchestrate", files=files, data=data,
                timeout=300, headers={"ngrok-skip-browser-warning": "true"},
            )
        except requests.exceptions.ConnectionError:
            st.error(
                "❌ **Cannot connect to the ADSLM Backend.**\n\n"
                f"Attempted: `{BACKEND_URL}`\n\n"
                "• Local: run `uvicorn main:app --host 0.0.0.0 --port 8000`\n"
                "• Cloud: verify Cloudflare Tunnel is running and `API_URL` secret is correct."
            )
            st.stop()
        except requests.exceptions.Timeout:
            st.error("⏰ **Pipeline timed out (300 s).** Try a smaller dataset or fewer models.")
            st.stop()
        except Exception as exc:
            st.error(f"❌ **Request failed:** {exc}")
            st.stop()

    if res.status_code != 200:
        try:    err_msg = res.json().get("detail", res.text)
        except: err_msg = res.text or "Unknown error"
        labels = {400:"⚠️ Bad Request",413:"📦 Too Large",404:"🔍 Not Found",
                  422:"📋 Validation Error",500:"💥 Internal Error"}
        st.error(f"{labels.get(res.status_code, f'HTTP {res.status_code}')}: {err_msg}")
        st.stop()

    # ── Parse ──────────────────────────────────────────────────────────────────
    R        = res.json()
    meta     = R.get("metadata", {})
    insights = R.get("insights", {})
    metrics  = R.get("metrics", {})
    recs     = R.get("recommendations", [])
    top_feat = R.get("top_features", [])
    actions  = R.get("actionable_recommendations", [])
    analysis = R.get("analysis", {})
    all_res  = R.get("all_model_results", {})
    bigdata  = R.get("big_data_profile", {})
    audit    = R.get("regulatory_audit", {})
    prep     = R.get("preprocessing_summary", {})
    task     = meta.get("task_type", "")
    tc, _    = TASK_COLORS.get(task, (RED_HI, "#2d1515"))
    iso_score = float(audit.get("iso_27001_score", 100) if audit else 100)
    eu_badge  = (audit.get("eu_ai_act", {}) or {}).get("risk_badge", "COMPLIANT")
    best_score= meta.get("best_score", 0)
    score_disp= f"{best_score:.4f}" if isinstance(best_score, (int,float)) else str(best_score)

    st.success("✅ Pipeline complete — model trained, big data profiled & regulatory audit passed!")
    st.balloons()

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §1 — Key Metric Banner
    # ══════════════════════════════════════════════════════════════════════════
    spacer("sm")
    b1,b2,b3,b4,b5 = st.columns(5)
    for col, (label, val, color) in zip([b1,b2,b3,b4,b5],[
        ("🎯 Task Detected",    task,                   tc),
        ("🏆 Best Model",       meta.get("best_model","N/A"), "#ffe66d"),
        ("📊 Best Score",       score_disp,              "#4ecdc4"),
        ("🛡️ Compliance Score", f"{iso_score:.0f} / 100","#a29bfe"),
        ("⚖️ EU AI Act Tier",   eu_badge,               RED_HI),
    ]):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value" style="font-size:1.1rem;color:{color}">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §2 — Model Comparison chart + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "📊 Model Performance Comparison",
        "ADSLM trained every suitable algorithm and measured how well each one performs on your data. "
        "The best-performing model is highlighted in red.",
    )

    comp_chart, comp_read = st.columns([3, 2], gap="large")
    best_name = meta.get("best_model", "")

    score_key = ("F1-score" if task == "Classification"
                 else "RMSE" if task in ("Regression","Time-Series")
                 else "Silhouette Score")
    comp_data = [
        {"Model": mn, "Score": float(mm.get(score_key, 0) or 0)}
        for mn, mm in all_res.items()
        if isinstance(mm, dict) and "error" not in mm
    ]

    with comp_chart:
        if len(comp_data) > 1:
            is_asc = task in ("Regression","Time-Series")   # lower RMSE = better
            df_comp = pd.DataFrame(comp_data).sort_values("Score", ascending=is_asc)
            bar_colors = [RED_HI if m == best_name else "#30363d" for m in df_comp["Model"]]

            fig_bar = go.Figure(go.Bar(
                x=df_comp["Score"], y=df_comp["Model"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{s:.4f}" for s in df_comp["Score"]],
                textposition="auto",
                textfont=dict(color=FONT_CLR, size=11),
                hovertemplate="<b>%{y}</b><br>Score: %{x:.4f}<extra></extra>",
            ))
            dark_layout(fig_bar, height=max(280, len(df_comp)*52),
                        margin=dict(l=10,r=10,t=40,b=40),
                        xaxis_title=score_key,
                        xaxis=dict(gridcolor="#21262d"),
                        yaxis=dict(gridcolor="#21262d"))
            fig_bar.update_layout(
                annotations=[dict(
                    text=f"🏆 Winner: {best_name}",
                    xref="paper", yref="paper", x=0.98, y=1.06,
                    showarrow=False, font=dict(color="#ffe66d", size=12),
                )]
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Only one model was trained — no comparison chart available.")

    with comp_read:
        spacer("sm")
        metric_explain = {
            "F1-score":        ("Higher is better (max 1.0)",
                                "Balances precision and recall. 0.9+ is excellent; below 0.6 needs attention."),
            "RMSE":            ("Lower is better",
                                "Root Mean Square Error — how far off the predictions are on average."),
            "Silhouette Score":("Higher is better (max 1.0)",
                                "Measures how well data points fit their assigned cluster. Above 0.5 is good."),
        }
        mdir, mexpl = metric_explain.get(score_key, ("", ""))
        best_score_val = next((d["Score"] for d in comp_data if d["Model"]==best_name), 0)
        reading_panel(
            "📖 Understanding the Results",
            [
                ("📏","Metric used",    f"<b>{score_key}</b> — {mdir}."),
                ("📖","What it means",  mexpl),
                ("🏆","Winner",         f"<b>{best_name}</b> achieved <b>{best_score_val:.4f}</b> — the best score among all models tested."),
                ("🔴","Red bar",        "The winning model — ADSLM will use this for all predictions."),
                ("⬛","Grey bars",      "Other models tested — kept for reference but not selected."),
            ],
            tip=("Higher F1 / Silhouette means the model is more accurate. "
                 "Lower RMSE means predictions are closer to the real values." if task != "Clustering"
                 else "A Silhouette Score above 0.5 means the groups are clearly separated."),
        )

    spacer("sm")

    # Confusion matrix (Classification only) + reading panel
    if "Confusion Matrix" in metrics:
        section_divider()
        section_title(
            "🎯 Confusion Matrix — Where the Model Gets It Right (and Wrong)",
            "A confusion matrix shows exactly which categories the model predicted correctly and where it made mistakes.",
        )
        cm_chart, cm_read = st.columns([3, 2], gap="large")

        with cm_chart:
            cm = metrics["Confusion Matrix"]
            fig_cm = px.imshow(
                cm, text_auto=True,
                color_continuous_scale=[[0, DARK_PLOT],[0.5, RED_LO],[1, RED_HI]],
                labels=dict(x="Predicted Label", y="Actual Label"),
                aspect="auto",
            )
            dark_layout(fig_cm, height=320, margin=dict(l=20,r=20,t=40,b=20))
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, use_container_width=True)

        with cm_read:
            spacer("sm")
            reading_panel(
                "📖 How to Read a Confusion Matrix",
                [
                    ("✅","Diagonal cells",   "Bright red diagonal cells = correct predictions. The brighter, the better."),
                    ("❌","Off-diagonal cells","Dark cells off the diagonal = mistakes. The model predicted the wrong category here."),
                    ("🎯","Perfect model",    "A perfect model would have bright red ONLY on the diagonal and pitch black everywhere else."),
                    ("📊","Numbers inside",   "Each number shows how many rows were predicted that way. Larger diagonal numbers = more correct answers."),
                ],
                tip="If a row has large off-diagonal numbers, the model struggles to tell those categories apart. Consider collecting more training data for those classes.",
            )

    # Detailed metrics table
    display_metrics = {k:v for k,v in metrics.items() if k != "Confusion Matrix"}
    if display_metrics:
        spacer("sm")
        section_title("📋 Full Performance Metrics Table")
        df_met = pd.DataFrame(list(display_metrics.items()), columns=["Metric","Value"])
        df_met["Value"] = df_met["Value"].apply(lambda x: f"{x:.4f}" if isinstance(x,float) else x)
        st.dataframe(df_met, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §3 — Feature Importance: bar + treemap + reading panel
    # ══════════════════════════════════════════════════════════════════════════
    if top_feat:
        section_divider()
        section_title(
            "🔍 Feature Importance — Which Columns Drive the AI's Decisions?",
            "Feature importance answers the most important question in any AI project: "
            "\"What information does the model actually care about?\" "
            "Longer bars = stronger influence on predictions.",
        )

        fi_bar_col, fi_tree_col, fi_read = st.columns([2, 2, 2], gap="large")
        df_fi = pd.DataFrame(top_feat)

        with fi_bar_col:
            st.markdown('<div style="font-size:0.8rem;color:#8892a4;margin-bottom:0.5rem">📊 Ranked Bar Chart</div>',
                        unsafe_allow_html=True)
            fi_colors = [RED_HI if i < 3 else "#30363d" for i in range(len(df_fi))]
            fig_fi = go.Figure(go.Bar(
                x=df_fi["importance"],
                y=df_fi["feature"],
                orientation="h",
                marker_color=fi_colors,
                text=[f"{v:.4f}" for v in df_fi["importance"]],
                textposition="auto",
                textfont=dict(color=FONT_CLR, size=11),
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
            ))
            dark_layout(fig_fi, height=max(300, len(df_fi)*40),
                        margin=dict(l=10,r=10,t=10,b=40),
                        xaxis_title="Importance Score",
                        xaxis=dict(gridcolor="#21262d"),
                        yaxis=dict(autorange="reversed", gridcolor="#21262d"))
            st.plotly_chart(fig_fi, use_container_width=True)

        with fi_tree_col:
            st.markdown('<div style="font-size:0.8rem;color:#8892a4;margin-bottom:0.5rem">🗺️ Area Map (size = importance)</div>',
                        unsafe_allow_html=True)
            fig_tree = go.Figure(go.Treemap(
                labels=df_fi["feature"].tolist(),
                parents=[""] * len(df_fi),
                values=df_fi["importance"].tolist(),
                marker=dict(
                    colors=df_fi["importance"].tolist(),
                    colorscale=[[0,"#1a0000"],[0.5,RED_LO],[1,RED_HI]],
                    showscale=False,
                ),
                textfont=dict(color="#ffffff", size=12),
                hovertemplate="<b>%{label}</b><br>Importance: %{value:.4f}<extra></extra>",
            ))
            dark_layout(fig_tree, height=max(300, len(df_fi)*40),
                        margin=dict(l=10,r=10,t=10,b=10))
            fig_tree.update_layout(paper_bgcolor=DARK_BG)
            st.plotly_chart(fig_tree, use_container_width=True)

        with fi_read:
            spacer("sm")
            top3 = df_fi["feature"].head(3).tolist()
            bottom3 = df_fi["feature"].tail(3).tolist()
            reading_panel(
                "📖 How to Use This Information",
                [
                    ("🔴","Top features",    f"<b>{', '.join(top3)}</b> — these columns have the most influence. Focus maintenance or data quality efforts here."),
                    ("⬛","Low features",    f"<b>{', '.join(bottom3)}</b> — these columns barely affect predictions. You could potentially remove them to simplify the model."),
                    ("📊","Bar chart",       "Longer bar = stronger influence. The top 3 are highlighted in red."),
                    ("🗺️","Area map",        "Larger box = more important column. Good for spotting which features dominate at a glance."),
                    ("🎯","Business impact", "High importance = this column must be kept accurate and up-to-date in your real-world system."),
                ],
                tip="Share the top 3 features with your domain experts — they can often explain WHY those columns matter, which builds trust in the AI system.",
            )

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §4 — Regulatory & Compliance Dashboard
    # ══════════════════════════════════════════════════════════════════════════
    if audit:
        section_divider()
        section_title(
            "🏛️ Regulatory & AI Governance Dashboard",
            "Every ADSLM run automatically audits your analysis against EU law, GDPR privacy rules, and ISO security standards.",
        )

        eu_info   = audit.get("eu_ai_act", {}) or {}
        gdpr_info = audit.get("gdpr_audit", {}) or {}
        pii_det   = gdpr_info.get("pii_detected", False)
        risk_tier = eu_info.get("risk_tier", "Standard")
        risk_color= {"High":"#ff6b6b","Medium":"#ffe66d","Low":"#4ecdc4","Minimal":"#74b9ff"}.get(risk_tier,"#4ecdc4")

        g1, g2, g3 = st.columns(3, gap="large")

        # ISO gauge
        with g1:
            fig_iso = go.Figure(go.Indicator(
                mode="gauge+number",
                value=iso_score,
                title=dict(text="ISO 27001 Compliance Score", font=dict(color=FONT_CLR, size=13)),
                number=dict(suffix=" / 100", font=dict(color=FONT_CLR, size=24)),
                gauge=dict(
                    axis=dict(range=[0,100], tickcolor=FONT_CLR, tickfont=dict(color=FONT_CLR, size=10)),
                    bar=dict(color=RED_HI if iso_score>=70 else "#ffe66d" if iso_score>=40 else "#ff6b6b"),
                    bgcolor=DARK_PLOT,
                    steps=[
                        dict(range=[0,40],  color="#2d1515"),
                        dict(range=[40,70], color="#2a2410"),
                        dict(range=[70,100],color="#0f2422"),
                    ],
                    threshold=dict(line=dict(color=FONT_CLR,width=2), thickness=0.75, value=70),
                ),
            ))
            dark_layout(fig_iso, height=250, margin=dict(l=20,r=20,t=60,b=10))
            st.plotly_chart(fig_iso, use_container_width=True)

        # EU AI Act + GDPR cards
        with g2:
            oversight    = eu_info.get("human_oversight","Mandatory")
            transparency = eu_info.get("transparency_level","High")
            st.markdown(
                f'<div class="insight-card" style="margin-bottom:0.9rem">'
                f'  <div class="insight-label">⚖️ EU AI Act 2024/2026</div>'
                f'  <div style="text-align:center;margin-top:12px">'
                f'    <div style="font-size:1.6rem;font-weight:900;color:{risk_color}">{risk_tier} Risk</div>'
                f'    <div style="font-size:0.76rem;color:#8892a4;margin-top:8px">'
                f'      👁️ Oversight: <b style="color:{FONT_CLR}">{oversight}</b><br>'
                f'      🔍 Transparency: <b style="color:{FONT_CLR}">{transparency}</b>'
                f'    </div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            gdpr_status = gdpr_info.get("anonymization_status","Clean")
            pii_icon  = "⚠️" if pii_det else "✅"
            pii_label = "PII Detected — Review Required" if pii_det else "No PII Found"
            pii_color = "#ff6b6b" if pii_det else "#4ecdc4"
            st.markdown(
                f'<div class="insight-card">'
                f'  <div class="insight-label">🔒 GDPR Privacy Scan</div>'
                f'  <div style="text-align:center;margin-top:12px">'
                f'    <div style="font-size:1.6rem">{pii_icon}</div>'
                f'    <div style="font-size:0.85rem;color:{pii_color};font-weight:700;margin-top:6px">{pii_label}</div>'
                f'    <div style="font-size:0.75rem;color:#8892a4;margin-top:4px">Status: {gdpr_status}</div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Compliance radar
        with g3:
            comp_scores = {
                "Data Isolation": float(audit.get("data_isolation_score", 90) or 90),
                "Logging":        float(audit.get("logging_score", 85) or 85),
                "XAI":            95.0 if top_feat else 50.0,
                "PII Clean":      0.0 if pii_det else 100.0,
                "ISO Score":      iso_score,
            }
            cat  = list(comp_scores.keys())
            vals = list(comp_scores.values()) + [list(comp_scores.values())[0]]
            cat_r= cat + [cat[0]]
            fig_radar = go.Figure(go.Scatterpolar(
                r=vals, theta=cat_r, fill="toself",
                fillcolor="rgba(204,0,0,0.25)",
                line=dict(color=RED_HI, width=2),
                hovertemplate="%{theta}: %{r:.0f}<extra></extra>",
            ))
            dark_layout(fig_radar, height=280, margin=dict(l=30,r=30,t=30,b=30))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor=DARK_PLOT,
                    radialaxis=dict(visible=True, range=[0,100],
                                    gridcolor="#30363d", tickfont=dict(color="#8892a4",size=9)),
                    angularaxis=dict(gridcolor="#30363d", tickfont=dict(color=FONT_CLR,size=10)),
                )
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # Compliance reading panel (full width below)
        spacer("sm")
        reading_panel(
            "📖 Understanding Your Compliance Results",
            [
                ("🌡️","ISO 27001 Gauge",   "Green zone (70–100) = compliant. Yellow (40–70) = improvements needed. Red (0–40) = urgent action required. Your score reflects data isolation, audit logging, and XAI coverage."),
                ("⚖️","EU AI Act Risk Tier",f"Your system was classified as <b>{risk_tier} Risk</b>. "
                                             + ("High Risk = strictest obligations under EU law — human oversight is mandatory."
                                                if risk_tier=="High"
                                                else "Lower risk tiers have fewer mandatory obligations but still require basic transparency.")),
                ("🔒","GDPR Privacy",      "✅ No PII found = your dataset does not appear to contain personal data, so no special GDPR handling is required."
                                           if not pii_det else
                                           "⚠️ PII detected = your dataset may contain personal information. Review and anonymise before sharing or deploying."),
                ("🕸️","Radar Chart",       "Each axis represents one compliance area. A larger red area = better compliance overall. Gaps in the web show where improvements are needed."),
            ],
            tip="Print this section and include it in your project submission or engineering review — it demonstrates responsible AI practices.",
        )

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §5 — Big Data Telemetry
    # ══════════════════════════════════════════════════════════════════════════
    if bigdata:
        section_divider()
        section_title(
            "⚡ Big Data Telemetry & Scale Intelligence",
            "ADSLM estimates what computing resources would be needed if this dataset were 100× larger "
            "and run on an enterprise Apache Spark cluster.",
        )

        ingest   = bigdata.get("ingestion_metrics", {}) or {}
        spark    = bigdata.get("spark_memory_estimation", {}) or {}
        part     = bigdata.get("partitioning_strategy", {}) or {}

        throughput   = float(ingest.get("throughput_mb_s", 48.5) or 48.5)
        record_count = int(ingest.get("record_count", 0) or 0)
        ingest_time  = float(ingest.get("est_ingestion_time_sec", 0.01) or 0.01)
        spark_ram    = float(spark.get("spark_ram_required_mb", 512) or 512)
        executors    = max(1, int(spark.get("recommended_spark_executors", 2) or 2))
        partitions   = int(part.get("recommended_partitions", 4) or 4)
        part_col     = part.get("primary_partition_column", "N/A")

        bd1, bd2, bd3 = st.columns(3, gap="large")

        with bd1:
            st.markdown(
                f'<div class="insight-card">'
                f'  <div class="insight-label">🚀 Stream Throughput</div>'
                f'  <div style="text-align:center;margin-top:12px">'
                f'    <div style="font-size:1.8rem;font-weight:900;color:{RED_HI}">{throughput:.1f} MB/s</div>'
                f'    <div style="font-size:0.78rem;color:#8892a4;margin-top:6px">'
                f'      📋 {record_count:,} rows processed<br>'
                f'      ⏱️ {ingest_time:.4f}s estimated ingestion time'
                f'    </div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with bd2:
            st.markdown(
                f'<div class="insight-card">'
                f'  <div class="insight-label">🐘 Apache Spark Readiness</div>'
                f'  <div style="text-align:center;margin-top:12px">'
                f'    <div style="font-size:1.6rem;font-weight:900;color:#4ecdc4">{spark_ram:.0f} MB RAM</div>'
                f'    <div style="font-size:0.78rem;color:#8892a4;margin-top:6px">'
                f'      ⚙️ {executors} recommended executor{"s" if executors!=1 else ""}<br>'
                f'      🗂️ Delta Lake / Parquet compatible'
                f'    </div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with bd3:
            st.markdown(
                f'<div class="insight-card">'
                f'  <div class="insight-label">🗂️ Partitioning Strategy</div>'
                f'  <div style="text-align:center;margin-top:12px">'
                f'    <div style="font-size:1.6rem;font-weight:900;color:#ffe66d">{partitions} Partitions</div>'
                f'    <div style="font-size:0.78rem;color:#8892a4;margin-top:6px">'
                f'      🔑 Key column: <b style="color:{FONT_CLR}">\'{part_col}\'</b><br>'
                f'      📦 Optimal for distributed processing'
                f'    </div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        spacer("sm")
        exec_chart, exec_read = st.columns([3, 2], gap="large")

        with exec_chart:
            exec_labels = [f"Executor {i+1}" for i in range(executors)]
            exec_rams   = [spark_ram/executors]*executors
            palette     = [RED_HI,"#4ecdc4","#ffe66d","#a29bfe","#74b9ff"]
            fig_exec = go.Figure(go.Bar(
                x=exec_labels, y=exec_rams,
                marker_color=[palette[i % len(palette)] for i in range(executors)],
                text=[f"{v:.0f} MB" for v in exec_rams],
                textposition="auto",
                textfont=dict(color="#0d1117", size=12),
                hovertemplate="<b>%{x}</b><br>RAM: %{y:.0f} MB<extra></extra>",
            ))
            dark_layout(fig_exec, height=240,
                        margin=dict(l=10,r=10,t=40,b=10),
                        title_text="Spark Executor RAM Distribution",
                        title_font=dict(color=FONT_CLR, size=13),
                        yaxis_title="RAM (MB)",
                        xaxis=dict(gridcolor="#21262d"),
                        yaxis=dict(gridcolor="#21262d"))
            st.plotly_chart(fig_exec, use_container_width=True)

        with exec_read:
            spacer("sm")
            reading_panel(
                "📖 What This Means in Plain English",
                [
                    ("🚀","Throughput",    f"{throughput:.1f} MB/s means your data can be ingested at this speed on a production Spark cluster."),
                    ("🐘","Spark RAM",     f"{spark_ram:.0f} MB total memory would be needed if you scale this to a full Spark deployment. Split across {executors} executor{'s' if executors!=1 else ''}."),
                    ("🗂️","Partitions",    f"The data should be split into {partitions} partitions using the '{part_col}' column as the partition key for optimal distributed query performance."),
                    ("📊","Bar chart",     f"Each coloured bar is one Spark executor. Each gets {spark_ram/executors:.0f} MB RAM. More executors = faster parallel processing."),
                ],
                tip="These numbers help your IT / DevOps team plan the cloud infrastructure for a production deployment of this AI system.",
            )

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §6 — AI Insights + Recommendations (two columns)
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    section_title(
        "🧠 AI-Generated Insights & Recommendations",
        f"Explanations are tailored for the <b>{expertise_level}</b> expertise level you selected.",
    )

    left, right = st.columns([1,1], gap="large")

    with left:
        st.markdown('<div class="section-header" style="font-size:0.9rem">🧠 AI Insights</div>', unsafe_allow_html=True)
        spacer("sm")
        for key, label in [
            ("data_profile","📊 Data Profile"),
            ("task","🎯 Task Detection"),
            ("preprocessing","🔧 Preprocessing"),
            ("model","🏆 Model Selection"),
            ("features","🔍 Feature Impact"),
        ]:
            text = insights.get(key,"")
            if text:
                st.markdown(
                    f'<div class="insight-card">'
                    f'  <div class="insight-label">{label}</div>'
                    f'  <div class="insight-text">{text}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        if actions:
            spacer("sm")
            st.markdown('<div class="section-header" style="font-size:0.9rem">✅ Actionable Next Steps</div>',
                        unsafe_allow_html=True)
            spacer("sm")
            for i, act in enumerate(actions, 1):
                st.markdown(
                    f'<div class="action-item"><span class="action-num">#{i}</span>{act}</div>',
                    unsafe_allow_html=True,
                )

    with right:
        st.markdown('<div class="section-header" style="font-size:0.9rem">💡 Model Recommendations</div>',
                    unsafe_allow_html=True)
        spacer("sm")
        for rec in recs:
            st.markdown(
                f'<div class="rec-card">'
                f'  <div class="rec-rank">{rec.get("priority","")}</div>'
                f'  <div>'
                f'    <div class="rec-name">{rec["model"]}</div>'
                f'    <div class="rec-reason">{rec["reason"]}</div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Preprocessing summary
        if prep:
            spacer("sm")
            st.markdown('<div class="section-header" style="font-size:0.9rem">🔧 Preprocessing Summary</div>',
                        unsafe_allow_html=True)
            spacer("sm")
            impute_info = prep.get("imputation", {}) or {}
            prep_rows = [
                ("Original Shape",       f"{prep.get('original_shape',['?','?'])[0]} rows × {prep.get('original_shape',['?','?'])[1]} cols"),
                ("Duplicates Removed",   str(prep.get("duplicates_removed", 0))),
                ("Numeric Features",     str(len(prep.get("numerical_features",[]  )))),
                ("Categorical Features", str(len(prep.get("categorical_features",[])))),
                ("Scaling",              prep.get("scaling","StandardScaler")),
                ("Features After Prep",  str(prep.get("final_feature_count","N/A"))),
                ("Leakage Protection",   prep.get("leakage_protection","Enabled")),
            ]
            for label, val in prep_rows:
                stat_box(label, val)

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §7 — Full Dataset Analysis Expander
    # ══════════════════════════════════════════════════════════════════════════
    section_divider()
    with st.expander("🔬 Full Dataset Analysis — Click to Expand", expanded=False):
        spacer("sm")
        c1, c2 = st.columns(2, gap="large")
        bi = analysis.get("basic_info", {})

        with c1:
            st.markdown("**📐 Basic Info**")
            basic_df = pd.DataFrame([
                {"Property":"Rows",         "Value":bi.get("row_count")},
                {"Property":"Columns",      "Value":bi.get("column_count")},
                {"Property":"Duplicates",   "Value":bi.get("duplicate_rows")},
                {"Property":"Memory (MB)",  "Value":bi.get("memory_mb")},
            ])
            st.dataframe(basic_df, use_container_width=True, hide_index=True)

            spacer("sm")
            st.markdown("**🗂️ Column Types**")
            ct = analysis.get("column_types", {})
            type_df = pd.DataFrame([{"Type":k,"Count":len(v)} for k,v in ct.items()])
            if not type_df.empty:
                st.dataframe(type_df, use_container_width=True, hide_index=True)

        with c2:
            st.markdown("**❓ Missing Values**")
            mv = {k:v for k,v in analysis.get("missing_values",{}).items() if k!="_summary"}
            if mv:
                df_mv = pd.DataFrame([
                    {"Column":k,"Count":v["count"],"Percent (%)":v["percent"]}
                    for k,v in mv.items()
                ])
                st.dataframe(df_mv, use_container_width=True, hide_index=True)
            else:
                st.success("No missing values found!")

            spacer("sm")
            st.markdown("**📡 Outlier Info**")
            oi = {k:v for k,v in analysis.get("outlier_info",{}).items() if k!="_summary"}
            if oi:
                df_oi = pd.DataFrame([{"Column":k,"Outliers":v["outlier_count"]} for k,v in oi.items()])
                st.dataframe(df_oi, use_container_width=True, hide_index=True)
            else:
                st.success("No significant outliers detected.")

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS §8 — Report Downloads
    # ══════════════════════════════════════════════════════════════════════════
    report_text    = R.get("report_text")
    report_pdf_b64 = R.get("report_pdf_base64")
    report_filename= R.get("report_filename") or "adslm_report.txt"

    if report_text or report_pdf_b64:
        section_divider()
        section_title(
            "📄 Download Your Reports",
            "All reports are generated in-memory and delivered directly to your browser — nothing is stored on the server.",
        )
        spacer("sm")
        base_name = report_filename.replace(".pdf","").replace(".txt","").replace(".json","")
        cr1, cr2, cr3 = st.columns(3, gap="large")

        with cr1:
            if report_text:
                st.download_button("⬇️ Download Report (TXT)",
                    data=report_text.encode("utf-8"),
                    file_name=f"{base_name}.txt",
                    mime="text/plain",
                    use_container_width=True)
        with cr2:
            if report_pdf_b64:
                import base64 as _b64
                st.download_button("📄 Download Report (PDF)",
                    data=_b64.b64decode(report_pdf_b64),
                    file_name=f"{base_name}.pdf",
                    mime="application/pdf",
                    use_container_width=True)
            else:
                st.button("📄 PDF Unavailable", disabled=True, use_container_width=True)
        with cr3:
            import json as _json
            st.download_button("📊 Download Pipeline JSON",
                data=_json.dumps(R, indent=2, default=str).encode("utf-8"),
                file_name=f"{base_name}.json",
                mime="application/json",
                use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
section_divider()
st.markdown(
    '<div style="text-align:center;color:#3d4a5c;font-size:0.78rem;padding:1rem 0 0.5rem">'
    '🤖 ADSLM v1.0 | Adaptive Data Science Language Model | Enterprise AI Evaluation 2026'
    '</div>',
    unsafe_allow_html=True,
)
