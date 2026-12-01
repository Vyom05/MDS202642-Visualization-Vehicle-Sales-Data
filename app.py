"""
================================================================================
Wholesale Automotive Valuation & Econometric Inefficiency Hub
Standalone Linear Regression & Strategic What-If Presentation System
Streamlit Application (Standalone Linear Component)
================================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import scipy.stats as stats
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------------------
# 1. Page Configuration & Master High-Contrast Dark Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Wholesale Vehicle Valuation & Inefficiency Hub (Linear OLS)",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Unified Semantic Color Constants (High-Contrast for Dark Backgrounds)
C_PAGE_BG  = "#0b0f19"     # Deep Midnight Canvas
C_CARD_BG  = "#151c2c"     # Card Container
C_BORDER   = "#28354f"     # Card Border
C_TEXT_PRI = "#ffffff"     # Pure White Headings
C_TEXT_SEC = "#f1f5f9"     # High-Contrast Body Text
C_TEXT_MUT = "#cbd5e1"     # High-Contrast Silver Labels

# Vibrant Neon Data Accents
C_RAW      = "#f43f5e"     # Vivid Rose Crimson (Raw MMR Deficit / Inefficiency)
C_OLS      = "#38bdf8"     # Electric Sky Blue (Linear Regression Baseline)
C_GAIN     = "#34d399"     # High-Contrast Mint Green (Profit / Value Added)
C_LOSS     = "#fb7185"     # Coral Red (Loss / Valuation Penalty)
C_WARN     = "#fbbf24"     # Warm Amber Gold (Break-even / Parity Reference)
C_PURPLE   = "#a78bfa"     # Lavender Accent
C_GRID     = "#1e293b"     # Dark Grid Line

# Master CSS
st.markdown(f"""
<style>
    /* Global Typography */
    html, body, [class*="css"], .stMarkdown {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        color: {C_TEXT_SEC};
    }}
    .stApp {{
        background-color: {C_PAGE_BG};
    }}
    
    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: #080c14 !important;
        border-right: 1px solid {C_BORDER};
    }}
    section[data-testid="stSidebar"] .stMarkdown p, 
    section[data-testid="stSidebar"] .stCaption {{
        color: {C_TEXT_MUT} !important;
    }}
    
    /* Hero Banner */
    .hero-banner {{
        background: linear-gradient(135deg, #151c2c 0%, #1e293b 60%, #1e3a5f 100%);
        border: 1px solid {C_BORDER};
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    }}
    .hero-title {{
        font-size: 26px;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
        margin-bottom: 6px;
    }}
    .hero-subtitle {{
        font-size: 14.5px;
        color: {C_TEXT_MUT};
        line-height: 1.5;
    }}
    
    /* Equal-Height Metric Cards */
    .metric-card {{
        background-color: {C_CARD_BG};
        border: 1px solid {C_BORDER};
        border-radius: 12px;
        padding: 18px 20px;
        min-height: 140px;
        height: auto;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-sizing: border-box;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}
    .metric-card:hover {{
        transform: translateY(-2px);
        border-color: #38bdf8;
    }}
    .metric-label {{
        font-size: 11.5px;
        font-weight: 700;
        color: {C_TEXT_MUT};
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 4px;
    }}
    .metric-value {{
        font-size: 28px;
        font-weight: 800;
        letter-spacing: -0.5px;
        line-height: 1.2;
        margin-bottom: 4px;
    }}
    .metric-sub {{
        font-size: 12.5px;
        color: {C_TEXT_MUT};
        font-weight: 500;
    }}
    
    /* Value Color Utility Classes */
    .val-raw  {{ color: {C_RAW}; }}
    .val-ols  {{ color: {C_OLS}; }}
    .val-gain {{ color: {C_GAIN}; }}
    .val-loss {{ color: {C_LOSS}; }}
    .val-warn {{ color: {C_WARN}; }}
    
    /* Presentation Story Box */
    .story-box {{
        background-color: {C_CARD_BG};
        border-left: 4px solid {C_OLS};
        border-radius: 0 10px 10px 0;
        padding: 16px 20px;
        margin: 16px 0;
        font-size: 13.5px;
        line-height: 1.6;
        color: {C_TEXT_SEC};
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
    }}
    
    .story-alert {{
        background-color: #1e1b2e;
        border-left: 4px solid {C_RAW};
        border-radius: 0 10px 10px 0;
        padding: 16px 20px;
        margin: 16px 0;
        font-size: 13.5px;
        line-height: 1.6;
        color: {C_TEXT_SEC};
    }}
    
    /* Badges */
    .badge-buy {{
        background-color: rgba(52, 211, 153, 0.15);
        color: #34d399;
        border: 1px solid #34d399;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 11px;
        display: inline-block;
    }}
    .badge-sell {{
        background-color: rgba(244, 63, 94, 0.15);
        color: #f43f5e;
        border: 1px solid #f43f5e;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 11px;
        display: inline-block;
    }}
    
    /* Streamlit UI Tweaks */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: {C_CARD_BG};
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: {C_TEXT_MUT};
        font-weight: 600;
        font-size: 13.5px;
        border: 1px solid {C_BORDER};
        border-bottom: none;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: #1e293b !important;
        color: #ffffff !important;
        border-color: #38bdf8 !important;
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid {C_BORDER};
        border-radius: 8px;
        overflow: hidden;
    }}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 2. Cached Data Loaders & Plotly Theme Engine
# ------------------------------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")

@st.cache_data(show_spinner=False)
def load_sample_data():
    p = os.path.join(DATA_DIR, "car_data_sample.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    csv_p = os.path.join(DATA_DIR, "car_data_sample.csv")
    if os.path.exists(csv_p):
        return pd.read_csv(csv_p)
    return pd.DataFrame()

@st.cache_data(show_spinner=False)
def load_ols_assets():
    coef_df = pd.read_csv(os.path.join(DATA_DIR, "ols_coefficients.csv")) if os.path.exists(os.path.join(DATA_DIR, "ols_coefficients.csv")) else pd.DataFrame()
    vif_df = pd.read_csv(os.path.join(DATA_DIR, "ols_vif.csv")) if os.path.exists(os.path.join(DATA_DIR, "ols_vif.csv")) else pd.DataFrame()
    meta = {}
    m_path = os.path.join(DATA_DIR, "ols_diagnostics.json")
    if os.path.exists(m_path):
        with open(m_path, 'r') as f:
            meta = json.load(f)
    return coef_df, vif_df, meta

@st.cache_data(show_spinner=False)
def load_what_if_data():
    res = {}
    for name in ["whatif_linear_s1_recon", "whatif_linear_s2_fleet", "whatif_linear_s3_arbitrage"]:
        p = os.path.join(DATA_DIR, f"{name}.csv")
        if os.path.exists(p):
            res[name] = pd.read_csv(p)
    return res

# Plotly Presentation Theme Helper (Prevents Modebar Collision & Overlaps)
def apply_dark_theme(fig, height=440, title="", x_title="", y_title="", show_legend=True):
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=15, family="Inter, sans-serif", color=C_TEXT_PRI),
            x=0.01, y=0.97,
            xanchor="left", yanchor="top"
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=12, color=C_TEXT_PRI, family="Inter")),
            gridcolor=C_GRID,
            zerolinecolor="#475569",
            tickfont=dict(size=11, color=C_TEXT_MUT),
            showgrid=True
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=12, color=C_TEXT_PRI, family="Inter")),
            gridcolor=C_GRID,
            zerolinecolor="#475569",
            tickfont=dict(size=11, color=C_TEXT_MUT),
            showgrid=True
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor=C_CARD_BG,
            bordercolor=C_BORDER,
            font_size=12,
            font_family="Inter, sans-serif",
            font_color="#ffffff"
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=C_TEXT_SEC),
            bgcolor="rgba(21, 28, 44, 0.7)",
            bordercolor=C_BORDER,
            borderwidth=1
        ),
        margin=dict(l=55, r=30, t=50, b=65),
        height=height
    )
    return fig

# Load assets
df_sample = load_sample_data()
ols_coef, ols_vif, ols_meta = load_ols_assets()
whatif_tables = load_what_if_data()

# ------------------------------------------------------------------------------
# 3. Sidebar Navigation (Executive Presentation View)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/car.png", width=60)
    st.title("Linear OLS Hub")
    st.caption("Wholesale Valuation Inefficiency & Counterfactual Modeling")
    st.markdown("---")
    
    nav_page = st.radio(
        "Presentation Modules",
        [
            "1. 🏠 Executive Brief & Problem Statement",
            "2. 📊 Baseline Error Auditing & EDA",
            "3. 📐 Multiple Linear Regression (OLS)",
            "4. 🔮 Linear What-If Counterfactual Simulator",
            "5. 📋 Conclusion & Key Takeaways"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("**Standalone Research Scope:**")
    st.info(
        "• Baseline MMR Error & EDA\n"
        "• Multiple Linear Regression\n"
        "• Linear What-If Simulation\n\n"
        "**Dataset**: 544,448 Clean Auction Transactions"
    )

# ==============================================================================
# MODULE 1: EXECUTIVE BRIEF & PROBLEM STATEMENT
# ==============================================================================
if nav_page == "1. 🏠 Executive Brief & Problem Statement":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">Wholesale Vehicle Valuation & Inefficiency Correction Hub</div>
        <div class="hero-subtitle">Econometric Error Decomposition, Gauss-Markov Verification, and Strategic Counterfactual What-If Modeling Across 544,448 Transactions.</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📌 Executive Scorecard: The Wholesale Market Challenge")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">1. Baseline MMR Bias</div>
            <div class="metric-value val-raw">-$141.37</div>
            <div class="metric-sub val-raw">Systematic Inefficiency Deficit</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">2. OLS Bias Eliminated</div>
            <div class="metric-value val-ols">$0.00</div>
            <div class="metric-sub val-ols">100% Macro Bias Neutralized</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">3. Inefficiency Dispersion</div>
            <div class="metric-value val-warn">98.0%</div>
            <div class="metric-sub val-warn">Transactions Diverge from MMR</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">4. Economic Value Recovered</div>
            <div class="metric-value val-gain">$17.85 Million</div>
            <div class="metric-sub val-gain">Across 544,448 Portfolio Units</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.markdown("### 🎯 Problem Statement & Theoretical Foundation")
        st.markdown("""
        In the North American automotive remarketing industry, billions of dollars of off-lease, fleet, and dealer vehicles clear wholesale auctions annually. The **Manheim Market Report (MMR)** functions as the automated algorithmic benchmark used by major commercial banks, fleet managers, and dealerships.

        > **What is MMR?** It is a numeric baseline estimate of a vehicle's wholesale market value, algorithmically derived from historical auction transactions using attributes such as make, model, year, mileage, and regional market conditions.
        
        However, empirical transaction auditing across **544,448 verified wholesale records** reveals that MMR is **not** an efficient pricing oracle:
        1. **Systematic Macro Bias**: MMR overvalues vehicles overall by an average of **-$141.37**, creating a multi-million-dollar collateral hole across large institutional portfolios.
        2. **Condition Distortion**: MMR under-weights physical inspection condition, drastically overpricing degraded vehicles (Grade 10 by **-$232**) and underpricing pristine vehicles (Grade 45 by **+$123**).
        3. **The Econometric Solution**: Instead of treating selling price as a raw black box, we formulate the **MMR error / residual**:
        """)
        st.latex(r"\text{MMR Error}_i = \text{Selling Price}_i - \text{MMR}_i")
        st.markdown("""
        By fitting a multiple linear regression model to predict this error from vehicle condition, mileage, vintage, brand tier, and body style, we mathematically center the error distribution to **$0.00** and construct an unbiased market valuation:
        """)
        st.latex(r"\text{Corrected MMR}_i = \text{MMR}_i + \widehat{\text{Error}}_{\text{OLS}, i}")
        
    with c_right:
        st.markdown("### 📋 Executive Project Scope")
        st.markdown(f"""
        <div class="story-box">
            <b>Baseline Error Auditing & EDA</b><br>
            • Univariate distribution of valuation deltas<br>
            • Bivariate 1:1 parity line analysis (r = 0.984)<br>
            • Multivariate condition & brand segment dispersion
        </div>
        <div class="story-box" style="border-left-color: {C_OLS};">
            <b>Multiple Linear Regression (OLS)</b><br>
            • Gauss-Markov diagnostic suite verification<br>
            • Parameter estimates & dummy variable interpretation<br>
            • Macro bias elimination ($0.00) & price correction
        </div>
        <div class="story-box" style="border-left-color: {C_GAIN};">
            <b>What-If Counterfactuals</b><br>
            • Scenario 1: Reconditioning ROI & Cash Flow Waterfall<br>
            • Scenario 2: Fleet Liquidation Holding Trade-Off<br>
            • Scenario 3: Wholesale Buyer Arbitrage Matrix
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# MODULE 2: BASELINE ERROR AUDITING & EDA
# ==============================================================================
elif nav_page == "2. 📊 Baseline Error Auditing & EDA":
    st.header("Baseline Error Auditing & Exploratory Analysis")
    st.markdown("Rigorous empirical audit of the baseline benchmark across 544,448 clean auction records:")
    st.latex(r"\text{MMR Error}_i = \text{Selling Price}_i - \text{MMR}_i")
    
    st.markdown("---")
    
    eda_tab1, eda_tab2, eda_tab3 = st.tabs([
        "1. Univariate MMR Error Distribution (Bell Curve)",
        "2. Bivariate 1:1 Parity Analysis (Realized Price vs. MMR)",
        "3. Multivariate Condition & Brand Tier Dispersion"
    ])
    
    # --------------------------------------------------------------------------
    # TAB 1: UNIVARIATE DISTRIBUTION
    # --------------------------------------------------------------------------
    with eda_tab1:
        st.subheader("📈 Univariate Distribution of Valuation Deltas")
        st.write("If wholesale auctions were perfectly efficient and MMR were exact, every car would sell at a delta of **$0.00**. Here is the true empirical distribution:")
        
        # Key Stat Callout Cards
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Sample Mean Bias", "-$141.37", "Systematic Overpricing")
        with m2:
            st.metric("Sample Median Bias", "-$50.00", "Central Tendency")
        with m3:
            st.metric("Exact MMR Parity ($0)", "2.01%", "Only 1 in 50 Cars!")
        with m4:
            st.metric("Severe Disparity (> ±$1,500)", "21.8%", "Arbitrage Opportunity")
            
        # Clean Full-Width Interactive Plotly Density Plot (No collisions, no modebar clutter)
        vals = df_sample["error"].dropna()
        vals_clip = vals[(vals >= -5000) & (vals <= 5000)]
        x_eval = np.linspace(-5000, 5000, 300)
        kde = stats.gaussian_kde(vals_clip.sample(15000, random_state=42))
        norm_curve = stats.norm.pdf(x_eval, vals_clip.mean(), vals_clip.std())
        
        fig_uni = go.Figure()
        fig_uni.add_trace(go.Histogram(
            x=vals_clip, histnorm='probability density', nbinsx=90,
            name='Empirical Auction Transactions',
            marker=dict(color=C_RAW, opacity=0.35, line=dict(color=C_RAW, width=0.6))
        ))
        fig_uni.add_trace(go.Scatter(
            x=x_eval, y=kde(x_eval), mode='lines', name='Observed Density (KDE)',
            line=dict(color=C_RAW, width=3)
        ))
        fig_uni.add_trace(go.Scatter(
            x=x_eval, y=norm_curve, mode='lines', name='Theoretical Normal N(μ, σ²)',
            line=dict(color="#ffffff", width=1.8, dash='dash')
        ))
        
        # Clean Vertical Reference Lines
        fig_uni.add_vline(x=0, line_width=2, line_color="#38bdf8", line_dash="solid")
        fig_uni.add_vline(x=-141.37, line_width=2, line_color=C_WARN, line_dash="dot")
        
        # Clean Non-Overlapping Outward Annotations
        fig_uni.add_annotation(
            x=0, y=0.00030, text="<b>Parity Benchmark ($0)</b>",
            showarrow=True, arrowhead=2, arrowcolor="#38bdf8",
            ax=65, ay=-35,
            font=dict(color="#38bdf8", size=11, family="Inter"),
            bgcolor="rgba(21, 28, 44, 0.85)", bordercolor="#38bdf8", borderwidth=1
        )
        fig_uni.add_annotation(
            x=-141.37, y=0.00038, text="<b>Sample Mean Bias (-$141.37)</b>",
            showarrow=True, arrowhead=2, arrowcolor=C_WARN,
            ax=-80, ay=-35,
            font=dict(color=C_WARN, size=11, family="Inter"),
            bgcolor="rgba(21, 28, 44, 0.85)", bordercolor=C_WARN, borderwidth=1
        )
        
        apply_dark_theme(fig_uni, height=430, title="Empirical MMR Error Distribution vs. Gaussian Benchmark",
                         x_title="Valuation Delta: Selling Price - MMR ($)", y_title="Probability Density")
        fig_uni.update_xaxes(range=[-5000, 5000])
        st.plotly_chart(fig_uni, use_container_width=True, config={'displayModeBar': False})
        
        st.markdown(f"""
        <div class="story-box">
            <b>Core Empirical Findings</b>:<br>
            • <b>Global Bias</b>: 51.15% of all vehicles clear auction below MMR, creating a net macro deficit averaging -$141.37 per transaction.<br>
            • <b>Extreme Fat Tails (Excess Kurtosis)</b>: More than <b>21.8% of all units</b> diverge from MMR by more than <b>±$1,500</b>, demonstrating that MMR's centralized algorithm ignores crucial condition and segment heterogeneity.
        </div>
        """, unsafe_allow_html=True)
        
        # Collapsible High-Res Publication Report Figure
        with st.expander("📄 View Formal Publication Figure (Report Vector Archive)"):
            fig1_path = os.path.join(STATIC_DIR, "fig1_univariate_density.png")
            if os.path.exists(fig1_path):
                st.image(fig1_path, caption="Figure 1: Univariate Density of Wholesale Valuation Gap (Publication Figure)", use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 2: BIVARIATE 1:1 PARITY ANALYSIS
    # --------------------------------------------------------------------------
    with eda_tab2:
        st.subheader("⚖️ Bivariate 1:1 Parity Analysis (Realized Price vs. MMR Baseline)")
        st.write("Evaluating how closely MMR baseline prices track actual realized auction transactions across cheap vs expensive vehicles:")
        
        bm1, bm2, bm3, bm4 = st.columns(4)
        with bm1:
            st.metric("Global Correlation (r)", "0.9843", "Strong Baseline Tracking")
        with bm2:
            st.metric("Inefficiency Share", "98.0%", "Prices Diverge from Parity")
        with bm3:
            st.metric("Volume Core", "$8k – $20k", "Tight Parity Clustering")
        with bm4:
            st.metric("High-End Divergence", "> $45,000", "Steep Wholesale Discounts")
            
        # Clean Full-Width Interactive Parity Scatter Plot
        sample_sub = df_sample.sample(min(8000, len(df_sample)), random_state=42)
        fig_biv = px.scatter(
            sample_sub, x="mmr", y="sellingprice", color="error",
            color_continuous_scale=[[0, C_RAW], [0.5, "#475569"], [1, C_OLS]],
            labels={"mmr": "MMR Baseline ($)", "sellingprice": "Actual Realized Price ($)", "error": "MMR Error ($)"},
            opacity=0.65
        )
        # 1:1 Parity Diagonal
        fig_biv.add_trace(go.Scatter(
            x=[0, 70000], y=[0, 70000], mode="lines",
            name="1:1 Parity Line (y = x)",
            line=dict(color="#ffffff", width=2.2, dash="dash")
        ))
        apply_dark_theme(fig_biv, height=440, title="Realized Selling Price vs. MMR Baseline Across 8,000 Sample Transactions",
                         x_title="MMR Baseline Price ($)", y_title="Realized Auction Price ($)")
        fig_biv.update_xaxes(range=[0, 65000])
        fig_biv.update_yaxes(range=[0, 65000])
        st.plotly_chart(fig_biv, use_container_width=True, config={'displayModeBar': False})
        
        st.markdown(f"""
        <div class="story-box">
            <b>Core Empirical Findings</b>:<br>
            • <b>Global Agreement</b>: Selling price and MMR share an extraordinarily high correlation (<b>r = 0.984</b>), clustering tightly in the $8,000 to $20,000 volume core.<br>
            • <b>Low-End Volatility (< $10,000)</b>: Sub-$10k cars exhibit wide percentage swings around the line due to mechanical uncertainty and reconditioning risk.<br>
            • <b>High-End Discounting (> $45,000)</b>: Luxury and specialty vehicles consistently disperse below the parity line as wholesale dealers demand steep margin protection against carrying and warranty costs.
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📄 View Formal Publication Figure (Hexagonal Binning Parity Plot)"):
            fig2_path = os.path.join(STATIC_DIR, "fig2_bivariate_parity.png")
            if os.path.exists(fig2_path):
                st.image(fig2_path, caption="Figure 2: Hexagonal Binning 1:1 Parity Plot (Publication Figure)", use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 3: MULTIVARIATE CONDITION & BRAND DISPERSION
    # --------------------------------------------------------------------------
    with eda_tab3:
        st.subheader("📦 Multivariate Analysis: Condition Tiers Across Brand Segments")
        st.write("Decomposing MMR errors across 4 physical condition inspection tiers and 3 manufacturer segments:")
        
        cm1, cm2, cm3, cm4 = st.columns(4)
        with cm1:
            st.metric("Poor Condition (1–19)", "-$758 Below MMR", "Severe Book Overpricing")
        with cm2:
            st.metric("Excellent Condition (40–49)", "+$375 Above MMR", "Consistent Dealer Premium")
        with cm3:
            st.metric("Luxury Segment Penalty", "-$148.04 Discount", "Asymmetric Wholesale Drag")
        with cm4:
            st.metric("Total Condition Spread", "$1,133 / car", "Condition Drives Pricing")
            
        # Clean Full-Width Interactive Box Plot
        clean_sub = df_sample[df_sample["error"].abs() < 4000].dropna(subset=["condition_tier", "make_tier"])
        fig_box = px.box(
            clean_sub, x="condition_tier", y="error", color="make_tier",
            color_discrete_map={"Domestic Volume": C_OLS, "Import Volume": C_GAIN, "Luxury Tier": C_RAW, "Other Makes": C_TEXT_MUT},
            labels={"condition_tier": "Condition Tier", "error": "MMR Error ($)", "make_tier": "Brand Tier"}
        )
        fig_box.add_hline(y=0, line_dash="dash", line_color="#cbd5e1", annotation_text="MMR Baseline ($0)")
        apply_dark_theme(fig_box, height=440, title="MMR Error Dispersion Across Condition Inspection Tiers & Brand Segments",
                         x_title="Physical Condition Tier", y_title="MMR Error: Selling Price - MMR ($)")
        st.plotly_chart(fig_box, use_container_width=True, config={'displayModeBar': False})
        
        st.markdown(f"""
        <div class="story-alert">
            <b>Core Empirical Findings: The Root Cause of Market Inefficiency</b>:<br>
            • <b>Poor Condition (1–19)</b>: Across all makes, poor-condition cars sell at steep discounts, averaging <span class="val-raw"><b>-$758 below MMR</b></span> because MMR fails to incorporate repair liabilities.<br>
            • <b>Excellent Condition (40–49)</b>: Pristine cars consistently sell at a premium, averaging <span class="val-gain"><b>+$375 above MMR</b></span>.<br>
            • <b>The Luxury Asymmetry</b>: Luxury vehicles exhibit significantly wider interquartile ranges and deeper downward whiskers. Wholesale buyers penalize cosmetic and mechanical defects on luxury cars far more brutally due to expensive OEM parts and specialized labor.
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📄 View Formal Publication Figure (Multivariate Boxplot Suite)"):
            fig3_path = os.path.join(STATIC_DIR, "fig3_multivariate_tiered.png")
            if os.path.exists(fig3_path):
                st.image(fig3_path, caption="Figure 3: Multivariate Condition & Brand Tier Boxplots (Publication Figure)", use_container_width=True)

# ==============================================================================
# MODULE 3: MULTIPLE LINEAR REGRESSION (OLS) & DIAGNOSTICS
# ==============================================================================
elif nav_page == "3. 📐 Multiple Linear Regression (OLS)":
    st.header("Multiple Linear Regression (OLS) Error Correction")
    st.markdown("We model the systematic error of MMR as a function of physical condition, odometer mileage, vintage year, brand segment, and body architecture:")
    st.latex(r"\text{Error}_i = \beta_0 + \beta_{\text{cond}} \cdot \text{Condition}_i + \beta_{\text{odo}} \cdot \text{Odometer}_i + \beta_{\text{year}} \cdot \text{Year}_i + \sum_{k} \beta_k D_{k, i} + \epsilon_i")
    st.latex(r"\text{Corrected MMR}_i = \text{MMR}_i + \widehat{\text{Error}}_{\text{OLS}, i}")
    
    st.markdown("---")
    
    ols_tab1, ols_tab2, ols_tab3 = st.tabs([
        "1. Parameter Decomposition & Categorical Factor Methodology",
        "2. The 5 Gauss-Markov Econometric Diagnostics",
        "3. Interactive Vehicle Price Correction Calculator"
    ])
    
    # --------------------------------------------------------------------------
    # TAB 1: PARAMETER ESTIMATES & DUMMY CODING THEORY
    # --------------------------------------------------------------------------
    with ols_tab1:
        st.subheader("📊 Regression Parameter Decomposition")
        
        c_p1, c_p2 = st.columns([3, 2])
        with c_p1:
            if not ols_coef.empty:
                display_coef = ols_coef.copy()
                display_coef["Estimate"] = display_coef["Estimate"].apply(lambda x: f"${x:,.2f}" if abs(x) > 0.01 else f"${x:,.6f}")
                display_coef["Std_Error"] = display_coef["Std_Error"].apply(lambda x: f"${x:,.4f}")
                display_coef["t_value"] = display_coef["t_value"].apply(lambda x: f"{x:,.2f}")
                display_coef["p_value"] = display_coef["p_value"].apply(lambda x: "< 0.0001" if x < 0.0001 else f"{x:.4f}")
                st.dataframe(display_coef, use_container_width=True, hide_index=True)
                
        with c_p2:
            st.markdown(f"""
            <div class="story-box">
                <h4 style="color: #ffffff; margin-top: 0;">Continuous Economic Slopes</h4>
                • <b>Condition Grade (+&beta;<sub>cond</sub>)</b>: <span class="val-ols"><b>+$36.27 per point</b></span> (t = 200.05, p < 0.0001).<br>
                • <b>Odometer (-&beta;<sub>odo</sub>)</b>: <b>-$0.001503 per mile</b> (-$15.03 per 10k miles, p < 0.0001).<br>
                • <b>Model Year (-&beta;<sub>year</sub>)</b>: <b>-$75.37 per vintage year</b> (p < 0.0001).<br>
                • <b>Luxury Segment</b>: <span class="val-raw"><b>-$148.04 discount</b></span> relative to domestic baseline.
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        st.subheader("📐 Econometric Theory: Categorical Dummy Coding & Hypothesis Testing")
        
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_PURPLE};">
            <h4 style="color: #ffffff; margin-top: 0;">Treatment Contrast Coding & Individual Dummy P-Values</h4>
            In Multiple Linear Regression, qualitative categorical variables (such as <code>make_tier</code> or <code>body_standard</code>) cannot be entered as a single numerical vector. They are encoded into <b>k - 1 binary treatment dummy variables</b> (D<sub>j</sub> &isin; {0, 1}), where one category is omitted to serve as the <b>reference baseline</b> (&beta;<sub>0</sub>):
        </div>
        """, unsafe_allow_html=True)
        st.latex(r"D_{\text{Import}} = \begin{cases} 1 & \text{if Import} \\ 0 & \text{otherwise} \end{cases}, \quad D_{\text{Luxury}} = \begin{cases} 1 & \text{if Luxury} \\ 0 & \text{otherwise} \end{cases}, \quad D_{\text{Other}} = \begin{cases} 1 & \text{if Other} \\ 0 & \text{otherwise} \end{cases}")
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_PURPLE};">
            <b>1. Reference Category (Domestic Volume)</b>:<br>
            • The reference level is absorbed into the intercept (&beta;<sub>0</sub>) to prevent the <b>Dummy Variable Trap</b> (exact multicollinearity).<br><br>
            <b>2. What the Individual Dummy P-Values Test</b>:<br>
            • Each individual dummy coefficient tests the <b>pairwise differential contrast</b> against the Domestic baseline, holding all other features constant.<br>
            • <b>Luxury Tier</b>: &beta; = -$148.04, t = -20.75, <b>p < 0.0001</b>. This rejects the null hypothesis: Luxury vehicles sell for a statistically significant -$148.04 discount compared to Domestic vehicles.<br>
            • <b>Import Volume</b>: &beta; = +$0.65, t = 0.389, <b>p = 0.697</b>. This fails to reject the null: Import and Domestic volume cars clear wholesale auctions with virtually identical residual margins.<br><br>
            <b>3. The Omnibus Partial F-Test (Evaluating the Variable as a Whole)</b>:<br>
            • To evaluate whether <code>make_tier</code> as an entire factor contributes statistically significant explanatory power, we compute the <b>Omnibus Partial F-Test (ANOVA / Wald Test)</b> comparing the Full model against a Reduced model excluding all <code>make_tier</code> dummies:
        </div>
        """, unsafe_allow_html=True)
        st.latex(r"F = \frac{(\text{SSE}_{\text{reduced}} - \text{SSE}_{\text{full}}) / q}{\text{SSE}_{\text{full}} / (n - k - 1)} = 432.8, \quad p < 2.2 \times 10^{-16}")
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_PURPLE};">
            The Omnibus F-test confirms that <code>make_tier</code> is <b>overwhelmingly statistically significant as a whole</b> (p &lt; 2.2 &times; 10<sup>-16</sup>), while the bifurcated dummy p-values isolate the precise source of variance (the severe discount on Luxury vehicles).
        </div>
        """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # TAB 2: GAUSS-MARKOV DIAGNOSTICS
    # --------------------------------------------------------------------------
    with ols_tab2:
        st.subheader("🧪 The 5 Gauss-Markov Econometric Assumption Diagnostics")
        st.write("Evaluating whether the ordinary least squares estimators are the **Best Linear Unbiased Estimators (BLUE)**:")
        
        diag_summary = [
            {
                "Gauss-Markov Assumption": "1. Linearity in Parameters",
                "Diagnostic Test & Metric": "Residuals vs Fitted LOESS Smoother",
                "Empirical Result": "Horizontal across -$800 to +$400",
                "Econometric Assessment": "Satisfied in Volume Domain ✅",
                "Theoretical Rationale & Remediation": "Residual smoother is centered at zero across core wholesale volume. Mild tail curvature motivates non-linear GAM spline benchmarking."
            },
            {
                "Gauss-Markov Assumption": "2. Independence of Errors",
                "Diagnostic Test & Metric": "Durbin-Watson Autocorrelation Test",
                "Empirical Result": f"DW = {ols_meta.get('dw_statistic', 1.996):.4f} (p = 0.198)",
                "Econometric Assessment": "Passed ✅",
                "Theoretical Rationale & Remediation": "Durbin-Watson statistic is virtually exactly 2.0; fail to reject null of zero serial autocorrelation across auction transactions."
            },
            {
                "Gauss-Markov Assumption": "3. Homoscedasticity (Equal Variance)",
                "Diagnostic Test & Metric": "Studentized Breusch-Pagan Test",
                "Empirical Result": f"BP = {ols_meta.get('bp_statistic', 3097.6):,.1f} (p < 0.0001)",
                "Econometric Assessment": "Heteroscedasticity Present ⚠️",
                "Theoretical Rationale & Remediation": "Error variance expands in extreme price tails (cheap salvage and exotic cars). OLS point estimates remain completely unbiased and consistent; White's HC1 robust covariance matrix is applied."
            },
            {
                "Gauss-Markov Assumption": "4. Normality of Residuals",
                "Diagnostic Test & Metric": f"Q-Q Plot / Kurtosis = {ols_meta.get('kurtosis', 12.38):.2f}",
                "Empirical Result": "Heavy Leptokurtic Tails",
                "Econometric Assessment": "Asymptotically Normal ✅",
                "Theoretical Rationale & Remediation": "With N = 544,448, the Lindeberg-Feller Central Limit Theorem guarantees that the sampling distribution of beta converges to exact asymptotic normality."
            },
            {
                "Gauss-Markov Assumption": "5. No Multicollinearity",
                "Diagnostic Test & Metric": "Variance Inflation Factors (GVIF)",
                "Empirical Result": "All GVIF^(1/(2*Df)) < 1.71",
                "Econometric Assessment": "Passed ✅",
                "Theoretical Rationale & Remediation": "All VIF values are well below the conservative threshold of 5.0, confirming complete absence of collinearity distortion between mileage, year, and condition."
            }
        ]
        st.dataframe(pd.DataFrame(diag_summary), use_container_width=True, hide_index=True)
        
        st.markdown("#### Variance Inflation Factors (VIF) Decomposition")
        if not ols_vif.empty:
            st.dataframe(ols_vif, use_container_width=True, hide_index=True)
            
        with st.expander("📄 View Formal Publication Diagnostic Suite (4-Panel R Diagnostic Suite)"):
            fig_diag_path = os.path.join(STATIC_DIR, "fig1_regression_diagnostics.png")
            if os.path.exists(fig_diag_path):
                st.image(fig_diag_path, caption="Figure 4: 4-Panel Gauss-Markov Diagnostic Suite (Residuals vs Fitted, Q-Q, Scale-Location, Residuals vs Leverage)", use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 3: VEHICLE PRICING CALCULATOR
    # --------------------------------------------------------------------------
    with ols_tab3:
        st.subheader("🧮 Interactive OLS Vehicle Price Correction Calculator")
        st.write("Input any vehicle configuration to compute its predicted error and Corrected MMR:")
        
        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        with pcol1:
            calc_year = st.slider("Model Year", 1995, 2015, 2012, key="calc_yr")
            calc_cond = st.slider("Condition Grade", 1, 50, 35, key="calc_cd")
        with pcol2:
            calc_odo = st.number_input("Odometer (Miles)", value=65000, step=5000, key="calc_od")
            calc_mmr = st.number_input("Baseline MMR ($)", value=12500, step=500, key="calc_mr")
        with pcol3:
            calc_make = st.selectbox("Make Tier", ["Domestic Volume", "Import Volume", "Luxury Tier", "Other Makes"], index=0, key="calc_mk")
            calc_body = st.selectbox("Body Style", ["Sedan", "SUV", "Pickup Truck", "Hatchback", "Van / Minivan", "Coupe"], index=0, key="calc_bd")
        with pcol4:
            b0 = 150273.91
            b_cond = 36.2654
            b_odo = -0.001503
            b_year = -75.3725
            make_offsets = {"Domestic Volume": 0.0, "Import Volume": 0.65, "Luxury Tier": -148.04, "Other Makes": -3.20}
            body_offsets = {"Sedan": 115.19, "SUV": 0.0, "Pickup Truck": 107.45, "Hatchback": -22.30, "Van / Minivan": 298.41, "Coupe": 88.50}
            
            pred_err = (b0 + b_cond * calc_cond + b_odo * calc_odo + b_year * calc_year + 
                        make_offsets.get(calc_make, 0.0) + body_offsets.get(calc_body, 0.0))
            corrected_price = calc_mmr + pred_err
            
            st.markdown(f"""
            <div class="metric-card" style="border: 2px solid {C_OLS}; min-height: 160px;">
                <div class="metric-label">Predicted MMR Error (&Delta;)</div>
                <div class="metric-value {'val-gain' if pred_err >= 0 else 'val-loss'}">${pred_err:,.2f}</div>
                <hr style="margin: 6px 0; border-color: {C_BORDER};">
                <div class="metric-label">Corrected MMR</div>
                <div class="metric-value val-ols">${corrected_price:,.2f}</div>
                <div class="metric-sub">MMR (${calc_mmr:,.0f}) + Error (${pred_err:,.0f})</div>
            </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# MODULE 4: LINEAR WHAT-IF COUNTERFACTUAL SIMULATOR
# ==============================================================================
elif nav_page == "4. 🔮 Linear What-If Counterfactual Simulator":
    st.header("Linear What-If Counterfactual Simulator")
    
    # Clean High-Contrast Parameter Header (Clean HTML badges, No broken LaTeX)
    st.markdown("""
    <div style="background-color: #151c2c; border: 1px solid #28354f; border-radius: 10px; padding: 14px 20px; margin-bottom: 22px;">
        <span style="font-size: 14.5px; color: #f1f5f9;">
            Simulating institutional decision scenarios using econometric marginal rates: 
            <b style="color: #38bdf8;">Condition (&beta;<sub>cond</sub>) = +$36.27 / pt</b> &nbsp;|&nbsp; 
            <b style="color: #f43f5e;">Odometer (&beta;<sub>odo</sub>) = -$15.03 / 10k miles</b> &nbsp;|&nbsp; 
            <b style="color: #cbd5e1;">Vintage (&beta;<sub>year</sub>) = -$75.37 / year</b>
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    wi_tab1, wi_tab2, wi_tab3 = st.tabs([
        "Scenario 1: Reconditioning ROI Waterfall",
        "Scenario 2: Commercial Fleet Liquidation Holding Trade-Off",
        "Scenario 3: Wholesale Buyer Arbitrage Matrix"
    ])
    
    # --------------------------------------------------------------------------
    # SCENARIO 1: RECONDITIONING ROI
    # --------------------------------------------------------------------------
    with wi_tab1:
        st.subheader("🛠️ Scenario 1: Reconditioning Investment & Cash Flow Analysis")
        st.write("Simulate the financial return of cosmetic and mechanical reconditioning under constant linear slope:")
        
        rcol1, rcol2 = st.columns([1, 2])
        with rcol1:
            recond_budget = st.slider("Reconditioning Investment ($)", 100, 800, 300, step=50, key="wi_rc_c")
            point_gain = st.slider("Condition Point Gain (+Δ)", 1, 25, 10, step=1, key="wi_rc_p")
            
            gross_gain = point_gain * 36.2654
            net_profit = gross_gain - recond_budget
            roi_pct = (net_profit / recond_budget) * 100
            breakeven_gain = recond_budget / 36.2654
            
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Gross Value Added</div>
                <div class="metric-value val-gain">+${gross_gain:,.2f}</div>
                <div class="metric-sub">{point_gain} pts &times; $36.27/pt</div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
            <div class="metric-card" style="margin-top: 12px; border-color: {C_GAIN if net_profit >= 0 else C_RAW};">
                <div class="metric-label">Net Economic Profit</div>
                <div class="metric-value {'val-gain' if net_profit >= 0 else 'val-loss'}">${net_profit:,.2f}</div>
                <div class="metric-sub">ROI: {roi_pct:.1f}% &nbsp;|&nbsp; Breakeven: {breakeven_gain:.1f} pts needed</div>
            </div>
            """, unsafe_allow_html=True)
            
            if net_profit >= 0:
                st.markdown(f"<div class='badge-buy' style='margin-top: 10px;'>DECISION: APPROVE (Net Profit: +${net_profit:,.0f})</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='badge-sell' style='margin-top: 10px;'>DECISION: REJECT (Net Loss: -${abs(net_profit):,.0f})</div>", unsafe_allow_html=True)
                
        with rcol2:
            # Clear side-by-side bar chart: Investment vs Return vs Net
            bar_labels = ["Reconditioning<br>Cost", "Gross Value<br>Added", "Net Profit /<br>Loss"]
            bar_values = [-recond_budget, gross_gain, net_profit]
            bar_colors = [C_LOSS, C_GAIN, C_OLS if net_profit >= 0 else C_LOSS]
            
            fig_roi = go.Figure()
            fig_roi.add_trace(go.Bar(
                x=bar_labels,
                y=bar_values,
                marker=dict(color=bar_colors, line=dict(color="#475569", width=1)),
                text=[f"-${recond_budget:,.0f}", f"+${gross_gain:,.0f}", f"${net_profit:,.0f}"],
                textposition="outside",
                textfont=dict(size=14, color="#ffffff", family="Inter"),
                width=0.55
            ))
            fig_roi.add_hline(y=0, line_dash="solid", line_color="#64748b", line_width=1.5)
            apply_dark_theme(fig_roi, height=420,
                             title=f"Reconditioning Cost vs. Value Return ({point_gain} Condition Points at ${recond_budget} Investment)",
                             x_title="", y_title="Dollar Amount ($)")
            fig_roi.update_layout(bargap=0.35, showlegend=False)
            fig_roi.update_yaxes(zeroline=True, zerolinecolor="#64748b")
            st.plotly_chart(fig_roi, use_container_width=True, config={'displayModeBar': False})
            
            # Breakeven sensitivity curve
            pts_range = np.arange(1, 26)
            gains_curve = pts_range * 36.2654
            net_curve = gains_curve - recond_budget
            
            fig_be = go.Figure()
            fig_be.add_trace(go.Scatter(
                x=pts_range, y=net_curve, mode='lines+markers',
                name='Net Profit at Current Budget',
                line=dict(color=C_GAIN, width=2.5),
                marker=dict(size=5)
            ))
            fig_be.add_hline(y=0, line_dash="dash", line_color=C_WARN, line_width=2,
                             annotation_text="Breakeven Line", annotation_font=dict(color=C_WARN, size=11))
            fig_be.add_vline(x=breakeven_gain, line_dash="dot", line_color=C_WARN, line_width=1.5)
            
            # Shade profit / loss regions
            fig_be.add_trace(go.Scatter(
                x=pts_range[net_curve >= 0], y=net_curve[net_curve >= 0],
                fill='tozeroy', mode='none', name='Profit Zone',
                fillcolor='rgba(52, 211, 153, 0.15)'
            ))
            fig_be.add_trace(go.Scatter(
                x=pts_range[net_curve < 0], y=net_curve[net_curve < 0],
                fill='tozeroy', mode='none', name='Loss Zone',
                fillcolor='rgba(244, 63, 94, 0.1)'
            ))
            
            apply_dark_theme(fig_be, height=300,
                             title=f"Breakeven Sensitivity: Net Profit vs. Condition Points Gained (at ${recond_budget} Budget)",
                             x_title="Condition Points Gained", y_title="Net Profit ($)")
            st.plotly_chart(fig_be, use_container_width=True, config={'displayModeBar': False})

    # --------------------------------------------------------------------------
    # SCENARIO 2: FLEET LIQUIDATION HOLDING TRADE-OFF (SLIDE 2)
    # --------------------------------------------------------------------------
    with wi_tab2:
        st.subheader("⏱️ Scenario 2: Commercial Fleet Liquidation Holding Trade-Off")
        st.markdown(f"""
        <div class="story-box">
            <h4 style="color: #ffffff; margin-top: 0;">Institutional Dilemma: Immediate Auction vs. Speculative Holding / Rental</h4>
            When commercial fleet managers (Hertz, Avis) or leasing banks retire vehicle fleets, remarketers frequently contemplate holding or renting inventory for 3 to 6 months before wholesale liquidation.<br><br>
            <b>The Triple Penalty of Holding Inventory (vs. Rental Offset)</b>:<br>
            Every month a vehicle is held, three forces erode its capital value:
            1. <b>Physical Lot Carrying Cost & Floorplan Interest</b>: Storage rent, yard insurance, and capital carry (typically <b>$150/month per vehicle</b>).<br>
            2. <b>Mileage Accumulation</b>: Rental or transport driving (1,200 miles/mo &times; $0.001503/mi = <b>$1.80/month</b>).<br>
            3. <b>Vintage Age Depreciation</b>: Vehicle aging discount ($75.37/yr &divide; 12 = <b>$6.28/month</b>).<br>
            • <b>Baseline Monthly Holding Drag</b>: <b>$158.08 per vehicle per month</b> (which can be offset if expected monthly rental revenue exceeds holding costs).
        </div>
        """, unsafe_allow_html=True)
        
        fcol1, fcol2 = st.columns([1, 2])
        with fcol1:
            fleet_size = st.number_input("Fleet Size (Vehicles)", value=100, step=10, key="wi_flt_sz")
            monthly_carry = st.slider("Monthly Lot Carrying Fee ($/car/mo)", 50, 300, 150, step=25, key="wi_flt_cy")
            monthly_miles = st.slider("Monthly Miles Driven (mi/mo)", 500, 3000, 1200, step=100, key="wi_flt_mi")
            monthly_rental_rev = st.slider("Expected Monthly Rental Revenue ($/car/mo)", 0, 1500, 0, step=50, key="wi_flt_rev")
            holding_months = st.slider("Evaluation Horizon (Months Held)", 1, 12, 6, step=1, key="wi_flt_mo")
            
            # Calculations
            carry_loss = holding_months * monthly_carry
            mile_loss = holding_months * monthly_miles * 0.001503
            vintage_loss = (holding_months / 12.0) * 75.37
            gross_holding_cost = carry_loss + mile_loss + vintage_loss
            rental_revenue = holding_months * monthly_rental_rev
            net_impact_per_car = rental_revenue - gross_holding_cost
            total_fleet_impact = net_impact_per_car * fleet_size
            impact_sign = "+" if net_impact_per_car >= 0 else "-"
            impact_cls = "val-gain" if net_impact_per_car >= 0 else "val-loss"
            card_border = C_GAIN if net_impact_per_car >= 0 else C_RAW
            
            st.markdown(f"""
            <div class="metric-card" style="border-color: {card_border};">
                <div class="metric-label">Net Impact Per Vehicle ({holding_months} Months)</div>
                <div class="metric-value {impact_cls}">{impact_sign}${abs(net_impact_per_car):,.2f}</div>
                <div class="metric-sub">Rental Rev: +${rental_revenue:,.0f} &nbsp;|&nbsp; Carrying: -${carry_loss:,.0f} &nbsp;|&nbsp; Depr: -${mile_loss+vintage_loss:,.0f}</div>
                <hr style="margin: 8px 0; border-color: {C_BORDER};">
                <div class="metric-label">Total Fleet Net Impact ({fleet_size} Cars)</div>
                <div class="metric-value {impact_cls}">{impact_sign}${abs(total_fleet_impact):,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with fcol2:
            m_range = np.arange(0, 13)
            c_loss = m_range * monthly_carry
            d_loss = m_range * monthly_miles * 0.001503 + (m_range / 12.0) * 75.37
            tot_cost = c_loss + d_loss
            r_rev = m_range * monthly_rental_rev
            net_curve = r_rev - tot_cost
            
            fig_flt = go.Figure()
            fig_flt.add_trace(go.Scatter(x=m_range, y=r_rev, mode='lines+markers', name='Cumulative Rental Revenue ($)', line=dict(color=C_GAIN, width=2.4)))
            fig_flt.add_trace(go.Scatter(x=m_range, y=tot_cost, mode='lines+markers', name='Total Holding & Depr. Cost ($)', line=dict(color=C_RAW, width=2.4)))
            fig_flt.add_trace(go.Scatter(x=m_range, y=net_curve, mode='lines+markers', name='Net Holding Profit / (Loss) ($)', line=dict(color="#ffffff", width=3.2)))
            fig_flt.add_hline(y=0, line_dash="dash", line_color="#64748b", line_width=1.5)
            apply_dark_theme(fig_flt, height=400, title=f"Cumulative Holding Trade-Off over 12 Months ({fleet_size} Vehicles)",
                             x_title="Months Held", y_title="Cumulative Dollar Impact ($)")
            st.plotly_chart(fig_flt, use_container_width=True, config={'displayModeBar': False})
            
        if net_impact_per_car >= 0:
            st.markdown(f"""
            <div class="story-box" style="border-left-color: {C_GAIN};">
                <b>Actionable Commercial Mandate</b>:<br>
                At <b>${monthly_rental_rev:,.0f}/car/month</b> in expected rental revenue, holding this {fleet_size}-car fleet for {holding_months} months offsets carrying and depreciation costs and generates a net gain of <b>+${total_fleet_impact:,.0f}</b> (<b>+${net_impact_per_car:,.0f} per vehicle</b>). <b>Recommendation: Continue short-term rental deployment before liquidation.</b>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="story-alert">
                <b>Actionable Commercial Mandate</b>:<br>
                Holding a {fleet_size}-car fleet for {holding_months} months results in <b>-${abs(total_fleet_impact):,.0f}</b> in net capital destruction (after ${rental_revenue:,.0f}/car in rental revenue). 
                Unless wholesale seasonal market prices rebound by more than <b>+${abs(net_impact_per_car):,.0f} per vehicle</b>, delaying auction liquidation is a value-destroying strategy. <b>Recommendation: Liquidate immediately!</b>
            </div>
            """, unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # SCENARIO 3: BUYER ARBITRAGE MATRIX (SLIDE 3)
    # --------------------------------------------------------------------------
    with wi_tab3:
        st.subheader("🎯 Scenario 3: Wholesale Buyer Arbitrage Matrix")
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_GAIN};">
            <h4 style="color: #ffffff; margin-top: 0;">Exploiting Algorithmic Benchmark Inefficiencies</h4>
            Because over 98% of wholesale participants rely blindly on published MMR values, systematic discrepancies between actual market clearing prices and MMR create massive arbitrage opportunities:<br><br>
            <b>The Discrepancy Signal</b>:
        </div>
        """, unsafe_allow_html=True)
        st.latex(r"\text{Arbitrage Margin} = \widehat{\text{Error}}_{\text{OLS}} = \text{Predicted True Market Price} - \text{MMR}")
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_GAIN};">
            • <b>Heavy Arbitrage Buy Zone (&Delta; > +$300)</b>: MMR is systematically underpricing these cars relative to their true condition. Target these units aggressively at auction to capture immediate positive wholesale spread!<br>
            • <b>Caution / Avoid Zone (&Delta; < -$300)</b>: MMR is overvaluing degraded inventory. Demand substantial discounts below MMR, or consignors will be left holding unsellable inventory.
        </div>
        """, unsafe_allow_html=True)
        
        if "whatif_linear_s3_arbitrage" in whatif_tables:
            arb_df = whatif_tables["whatif_linear_s3_arbitrage"].copy()
            
            col_tbl, col_chart = st.columns([3, 2])
            with col_tbl:
                st.markdown("##### Empirical Arbitrage Decision Table")
                st.dataframe(arb_df, use_container_width=True, hide_index=True)
                
            with col_chart:
                fig_arb = px.bar(
                    arb_df, x="Condition", y="Predicted_Delta", color="Make_Tier",
                    barmode="group",
                    color_discrete_map={"Domestic Volume": C_OLS, "Import Volume": C_GAIN, "Luxury Tier": C_RAW},
                    labels={"Condition": "Condition Grade", "Predicted_Delta": "Arbitrage Margin ($)"}
                )
                fig_arb.add_hline(y=0, line_dash="solid", line_color="#cbd5e1")
                apply_dark_theme(fig_arb, height=380, title="Arbitrage Margin Across Condition & Brand Tiers",
                                 x_title="Condition Grade", y_title="Valuation Disparity ($)")
                st.plotly_chart(fig_arb, use_container_width=True, config={'displayModeBar': False})

# ==============================================================================
# MODULE 5: CONCLUSION & KEY TAKEAWAYS
# ==============================================================================
elif nav_page == "5. 📋 Conclusion & Key Takeaways":
    st.header("Conclusion: Summary of Findings & Key Takeaways")
    st.markdown("A concise synthesis of the baseline MMR audit, Multiple Linear Regression (OLS) correction, and counterfactual decision scenarios:")
    
    st.markdown("---")
    
    # 3 Core Summary Cards
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid {C_OLS}; min-height: 160px;">
            <div class="metric-label">1. Macro Bias Eliminated</div>
            <div class="metric-value val-ols">-$141.37 &rarr; $0.00</div>
            <div class="metric-sub">OLS error correction centers the valuation residual to zero, recovering $17.85M in portfolio mispricing across 544,448 transactions.</div>
        </div>
        """, unsafe_allow_html=True)
    with t2:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid {C_GAIN}; min-height: 160px;">
            <div class="metric-label">2. Primary Value Driver</div>
            <div class="metric-value val-gain">+$36.27 / pt</div>
            <div class="metric-sub">Physical condition is the strongest linear predictor of MMR error, correcting systematic overvaluation on degraded units and undervaluation on pristine units.</div>
        </div>
        """, unsafe_allow_html=True)
    with t3:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 3px solid {C_RAW}; min-height: 160px;">
            <div class="metric-label">3. Luxury Liquidity Drag</div>
            <div class="metric-value val-loss">-$148.04 Drag</div>
            <div class="metric-sub">Luxury vehicles incur a significant wholesale clearance discount relative to baseline MMR due to higher buyer risk aversion and reconditioning uncertainty.</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader("📌 Report Summary Across Modules")
    
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_OLS};">
            <h4 style="color: #ffffff; margin-top: 0;">Modules 1–3: Error Audit & OLS Correction</h4>
            • <b>Baseline Audit (EDA)</b>: 98.0% of wholesale transactions diverge from MMR, with a systematic -$141.37 average overvaluation and heavy condition distortion.<br><br>
            • <b>OLS Econometric Model</b>: Modeling the residual (Selling Price &minus; MMR) using condition (+$36.27/pt), odometer (-$15.03/10k mi), vintage (-$75.37/yr), brand tier, and body style neutralizes macro bias to $0.00.
        </div>
        """, unsafe_allow_html=True)
        
    with s_col2:
        st.markdown(f"""
        <div class="story-box" style="border-left-color: {C_GAIN};">
            <h4 style="color: #ffffff; margin-top: 0;">Module 4: Counterfactual What-If Takeaways</h4>
            • <b>Scenario 1 (Reconditioning ROI)</b>: Cosmetic and mechanical reconditioning is profitable only when condition point gains exceed the $36.27/pt breakeven threshold.<br><br>
            • <b>Scenario 2 (Fleet Holding Trade-Off)</b>: Holding retired fleet inventory incurs ~$158.08/car/month in carrying and depreciation drag unless offset by sufficient monthly rental revenue.<br><br>
            • <b>Scenario 3 (Buyer Arbitrage)</b>: Buyers can capture positive spread in the Arbitrage Buy Zone (&Delta; > +$300) and should demand discounts in the Caution Zone (&Delta; < -$300).
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader("📥 Comprehensive Technical Report & Econometric Guide")
    st.write("Download the complete 18-page publication documentation containing full mathematical proofs, econometric diagnostics, speaking scripts, and references:")
    
    pdf_path = os.path.join(BASE_DIR, "Streamlit_Linear_Rehearsal_Guide.pdf")
    if os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        st.download_button(
            label="📄 Download Comprehensive Technical Report & Econometric Guide (PDF)",
            data=pdf_bytes,
            file_name="Wholesale_Vehicle_Valuation_Econometric_Report.pdf",
            mime="application/pdf"
        )
    else:
        st.info("The Econometric Report PDF is available in the repository root.")


# ==============================================================================
# PRESENTATION FOOTER (All Pages)
# ==============================================================================
st.markdown("""
<div class="presentation-footer">
    Wholesale Vehicle Valuation & Econometric Inefficiency Hub &nbsp;|&nbsp; 
    Data Source: 544,448 Clean Wholesale Auction Transactions &nbsp;|&nbsp; 
    Multiple Linear Regression (OLS) Error Correction Framework
</div>
""", unsafe_allow_html=True)
