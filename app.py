import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .main {
        background-color: #0d1117;
    }

    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stDateInput label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #e6edf3 !important;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #161b22 0%, #1c2333 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 18px 22px;
        margin: 6px 0;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #58a6ff; }

    .metric-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #8b949e;
        margin-bottom: 6px;
    }
    .metric-value {
        font-family: 'Space Mono', monospace;
        font-size: 22px;
        font-weight: 700;
        color: #e6edf3;
    }
    .metric-delta-pos { color: #3fb950; font-size: 13px; }
    .metric-delta-neg { color: #f85149; font-size: 13px; }

    /* Section Headers */
    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #58a6ff;
        border-bottom: 1px solid #21262d;
        padding-bottom: 8px;
        margin: 24px 0 16px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0d1117 0%, #1c2333 50%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .hero-ticker {
        font-family: 'Space Mono', monospace;
        font-size: 42px;
        font-weight: 700;
        color: #58a6ff;
        line-height: 1;
    }
    .hero-company {
        font-size: 18px;
        color: #8b949e;
        margin-top: 6px;
    }
    .hero-price {
        font-family: 'Space Mono', monospace;
        font-size: 36px;
        font-weight: 700;
        color: #e6edf3;
    }

    /* Signal Badge */
    .signal-buy {
        background: rgba(63, 185, 80, 0.15);
        border: 1px solid #3fb950;
        color: #3fb950;
        border-radius: 20px;
        padding: 6px 18px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1px;
        display: inline-block;
    }
    .signal-sell {
        background: rgba(248, 81, 73, 0.15);
        border: 1px solid #f85149;
        color: #f85149;
        border-radius: 20px;
        padding: 6px 18px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1px;
        display: inline-block;
    }
    .signal-hold {
        background: rgba(210, 153, 34, 0.15);
        border: 1px solid #d29922;
        color: #d29922;
        border-radius: 20px;
        padding: 6px 18px;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1px;
        display: inline-block;
    }

    /* Info Box */
    .info-box {
        background-color: #161b22;
        border-left: 3px solid #58a6ff;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 13px;
        color: #8b949e;
    }

    /* Plotly chart container */
    .js-plotly-plot { border-radius: 12px; }

    /* Streamlit widget overrides */
    .stSelectbox > div > div {
        background-color: #161b22 !important;
        border-color: #30363d !important;
        color: #e6edf3 !important;
    }
    div[data-baseweb="select"] {
        background-color: #161b22 !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #238636, #2ea043);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 24px;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #161b22;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #8b949e;
        border-radius: 8px;
        font-weight: 600;
        font-size: 13px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #21262d !important;
        color: #58a6ff !important;
    }

    /* Hide default streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ──────────────────────────────────────────────────────────────────
POPULAR_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NVDA", "NFLX",
    "AMD", "INTC", "BABA", "JPM", "GS", "BAC", "V", "MA",
    "JNJ", "PFE", "MRNA", "UNH", "XOM", "CVX", "WMT", "COST",
    "DIS", "SBUX", "NKE", "ADBE", "CRM", "ORCL"
]

PERIOD_MAP = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "2 Years": "2y",
    "5 Years": "5y"
}

# ─── Helper Functions ────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_stock_data(ticker: str, period: str) -> pd.DataFrame:
    """Fetch OHLCV data from Yahoo Finance."""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if df.empty:
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=300)
def fetch_stock_info(ticker: str) -> dict:
    """Fetch stock meta information."""
    try:
        info = yf.Ticker(ticker).info
        return info
    except Exception:
        return {}

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators."""
    df = df.copy()
    # Moving Averages
    df["MA20"]  = df["Close"].rolling(20).mean()
    df["MA50"]  = df["Close"].rolling(50).mean()
    df["MA200"] = df["Close"].rolling(200).mean()

    # Bollinger Bands
    rolling_std = df["Close"].rolling(20).std()
    df["BB_upper"] = df["MA20"] + 2 * rolling_std
    df["BB_lower"] = df["MA20"] - 2 * rolling_std

    # RSI
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df["Close"].ewm(span=12).mean()
    ema26 = df["Close"].ewm(span=26).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_hist"]   = df["MACD"] - df["MACD_signal"]

    # Volume MA
    df["Vol_MA20"] = df["Volume"].rolling(20).mean()

    # Daily Return
    df["Daily_Return"] = df["Close"].pct_change() * 100
    return df

def ml_forecast(df: pd.DataFrame, days_ahead: int = 30):
    """Linear Regression forecast."""
    df_clean = df.dropna(subset=["Close"])
    X = np.arange(len(df_clean)).reshape(-1, 1)
    y = df_clean["Close"].values

    model = LinearRegression()
    model.fit(X, y)

    y_pred_hist = model.predict(X)
    mae  = mean_absolute_error(y, y_pred_hist)
    rmse = np.sqrt(mean_squared_error(y, y_pred_hist))
    r2   = r2_score(y, y_pred_hist)

    future_X = np.arange(len(df_clean), len(df_clean) + days_ahead).reshape(-1, 1)
    future_prices = model.predict(future_X)

    last_date   = df_clean.index[-1]
    future_dates = pd.date_range(last_date + timedelta(days=1), periods=days_ahead, freq="B")

    return future_dates, future_prices, {"MAE": mae, "RMSE": rmse, "R2": r2}

def generate_signal(df: pd.DataFrame) -> tuple:
    """Generate simple Buy/Hold/Sell signal from indicators."""
    if df.empty or len(df) < 50:
        return "HOLD", "Insufficient data for signal generation."

    latest = df.dropna().iloc[-1]
    score  = 0
    reasons = []

    # MA crossover
    if latest.get("MA20", 0) > latest.get("MA50", 0):
        score += 1
        reasons.append("✅ MA20 above MA50 (bullish crossover)")
    else:
        score -= 1
        reasons.append("🔴 MA20 below MA50 (bearish crossover)")

    # RSI
    rsi = latest.get("RSI", 50)
    if rsi < 30:
        score += 2
        reasons.append(f"✅ RSI = {rsi:.1f} — Oversold (potential reversal)")
    elif rsi > 70:
        score -= 2
        reasons.append(f"🔴 RSI = {rsi:.1f} — Overbought (potential pullback)")
    else:
        reasons.append(f"🟡 RSI = {rsi:.1f} — Neutral zone")

    # MACD
    if latest.get("MACD", 0) > latest.get("MACD_signal", 0):
        score += 1
        reasons.append("✅ MACD above signal line (bullish momentum)")
    else:
        score -= 1
        reasons.append("🔴 MACD below signal line (bearish momentum)")

    # Bollinger Bands
    close = latest["Close"]
    if close < latest.get("BB_lower", close):
        score += 1
        reasons.append("✅ Price below lower Bollinger Band (potential bounce)")
    elif close > latest.get("BB_upper", close):
        score -= 1
        reasons.append("🔴 Price above upper Bollinger Band (potential reversal)")

    if score >= 2:
        return "BUY", reasons
    elif score <= -2:
        return "SELL", reasons
    else:
        return "HOLD", reasons

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Smart Stock Analyzer")
    st.markdown("---")

    st.markdown("### 🔍 Stock Ticker")
    ticker_input = st.text_input("Enter Ticker Symbol", value="AAPL", max_chars=10,
                                  placeholder="e.g. AAPL, TSLA...")
    ticker = ticker_input.strip().upper()

    st.markdown("### 📊 Popular Tickers")
    selected_popular = st.selectbox("Or choose from popular stocks",
                                    options=["-- Select --"] + POPULAR_TICKERS)
    if selected_popular != "-- Select --":
        ticker = selected_popular

    st.markdown("### 📅 Time Period")
    period_label = st.selectbox("Select Period", list(PERIOD_MAP.keys()), index=3)
    period = PERIOD_MAP[period_label]

    st.markdown("### 🤖 ML Forecast")
    forecast_days = st.slider("Forecast Days Ahead", 7, 90, 30, step=7)

    st.markdown("### 🕯️ Chart Type")
    chart_type = st.radio("Price Chart", ["Candlestick", "Line"], horizontal=True)

    st.markdown("---")
    analyze_btn = st.button("🚀 Analyze")

    st.markdown("""
    <div class='info-box'>
    Data sourced from Yahoo Finance via <b>yfinance</b>. 
    ML forecast uses Linear Regression. 
    Not financial advice.
    </div>
    """, unsafe_allow_html=True)

# ─── Main Content ────────────────────────────────────────────────────────────────
if not ticker:
    st.info("Enter a stock ticker in the sidebar and click **Analyze**.")
    st.stop()

# Auto-load or on button click
if analyze_btn or "last_ticker" not in st.session_state:
    st.session_state.last_ticker = ticker
    st.session_state.last_period = period

# Use session-state ticker
ticker  = st.session_state.get("last_ticker", ticker)
period  = st.session_state.get("last_period", period)

with st.spinner(f"Fetching data for **{ticker}**…"):
    df   = fetch_stock_data(ticker, period)
    info = fetch_stock_info(ticker)

if df.empty:
    st.error(f"❌ Could not fetch data for **{ticker}**. Check the ticker symbol.")
    st.stop()

df = compute_indicators(df)
signal, reasons = generate_signal(df)
future_dates, future_prices, ml_metrics = ml_forecast(df, forecast_days)

latest   = df.iloc[-1]
prev     = df.iloc[-2] if len(df) > 1 else df.iloc[-1]
price_chg = latest["Close"] - prev["Close"]
pct_chg   = (price_chg / prev["Close"]) * 100
color_chg = "#3fb950" if price_chg >= 0 else "#f85149"
arrow     = "▲" if price_chg >= 0 else "▼"

# ─── Hero Banner ─────────────────────────────────────────────────────────────────
company_name = info.get("longName", ticker)
sector       = info.get("sector", "—")
industry     = info.get("industry", "—")

sig_class = {"BUY": "signal-buy", "SELL": "signal-sell", "HOLD": "signal-hold"}[signal]
sig_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[signal]

st.markdown(f"""
<div class='hero-banner'>
  <div style='display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;'>
    <div>
      <div class='hero-ticker'>{ticker}</div>
      <div class='hero-company'>{company_name}</div>
      <div style='margin-top:10px; font-size:12px; color:#8b949e;'>
        {sector} &nbsp;|&nbsp; {industry}
      </div>
    </div>
    <div style='text-align:right;'>
      <div class='hero-price'>${latest["Close"]:.2f}</div>
      <div style='color:{color_chg}; font-family:Space Mono,monospace; font-size:15px; margin-top:4px;'>
        {arrow} ${abs(price_chg):.2f} ({pct_chg:+.2f}%)
      </div>
      <div style='margin-top:12px;'>
        <span class='{sig_class}'>{sig_emoji} {signal} SIGNAL</span>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Key Metrics Row ─────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Key Metrics</div>", unsafe_allow_html=True)
m1, m2, m3, m4, m5, m6 = st.columns(6)

def metric_card(col, label, value, delta=None, delta_color=None):
    delta_html = ""
    if delta is not None:
        dc = delta_color or ("#3fb950" if str(delta).startswith("+") or (isinstance(delta, (int, float)) and delta >= 0) else "#f85149")
        delta_html = f"<div style='color:{dc}; font-size:12px; margin-top:4px;'>{delta}</div>"
    col.markdown(f"""
    <div class='metric-card'>
      <div class='metric-label'>{label}</div>
      <div class='metric-value'>{value}</div>
      {delta_html}
    </div>
    """, unsafe_allow_html=True)

metric_card(m1, "Open",  f"${latest['Open']:.2f}")
metric_card(m2, "High",  f"${latest['High']:.2f}")
metric_card(m3, "Low",   f"${latest['Low']:.2f}")
metric_card(m4, "Volume", f"{latest['Volume']/1e6:.2f}M")
metric_card(m5, "52W High", f"${df['High'].max():.2f}")
metric_card(m6, "52W Low",  f"${df['Low'].min():.2f}")

# ─── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Price Chart", "📉 Technical Indicators", "🤖 ML Forecast", "📋 Signal Analysis", "ℹ️ Company Info"
])

# ─── Tab 1: Price Chart ──────────────────────────────────────────────────────────
with tab1:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25], vertical_spacing=0.04)

    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"], name="OHLC",
            increasing_line_color="#3fb950", decreasing_line_color="#f85149"
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["Close"], name="Close",
            line=dict(color="#58a6ff", width=2),
            fill="tozeroy", fillcolor="rgba(88,166,255,0.07)"
        ), row=1, col=1)

    # Moving Averages
    fig.add_trace(go.Scatter(x=df.index, y=df["MA20"],  name="MA20",
                             line=dict(color="#d29922", width=1.2, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MA50"],  name="MA50",
                             line=dict(color="#a371f7", width=1.2, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MA200"], name="MA200",
                             line=dict(color="#f78166", width=1.2, dash="dash")), row=1, col=1)

    # Bollinger Bands
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
                             line=dict(color="#8b949e", width=0.8, dash="dot"), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB Bands",
                             line=dict(color="#8b949e", width=0.8, dash="dot"),
                             fill="tonexty", fillcolor="rgba(139,148,158,0.07)"), row=1, col=1)

    # Volume
    colors = ["#3fb950" if c >= o else "#f85149" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=colors, opacity=0.6), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["Vol_MA20"], name="Vol MA20",
                             line=dict(color="#d29922", width=1)), row=2, col=1)

    fig.update_layout(
        height=600, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(color="#8b949e", family="IBM Plex Sans"),
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
        xaxis_rangeslider_visible=False,
        margin=dict(t=10, b=10)
    )
    fig.update_xaxes(gridcolor="#21262d", zerolinecolor="#21262d")
    fig.update_yaxes(gridcolor="#21262d", zerolinecolor="#21262d")
    st.plotly_chart(fig, use_container_width=True)

# ─── Tab 2: Technical Indicators ─────────────────────────────────────────────────
with tab2:
    col_l, col_r = st.columns(2)

    # RSI
    with col_l:
        st.markdown("<div class='section-header'>RSI (14)</div>", unsafe_allow_html=True)
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(
            x=df.index, y=df["RSI"], name="RSI",
            line=dict(color="#58a6ff", width=2)
        ))
        fig_rsi.add_hline(y=70, line_dash="dot", line_color="#f85149", annotation_text="Overbought 70")
        fig_rsi.add_hline(y=30, line_dash="dot", line_color="#3fb950", annotation_text="Oversold 30")
        fig_rsi.add_hrect(y0=30, y1=70, fillcolor="rgba(88,166,255,0.04)", line_width=0)
        fig_rsi.update_layout(
            height=260, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e"), margin=dict(t=10, b=10),
            yaxis=dict(range=[0, 100], gridcolor="#21262d"),
            xaxis=dict(gridcolor="#21262d")
        )
        st.plotly_chart(fig_rsi, use_container_width=True)
        rsi_now = df["RSI"].iloc[-1]
        if rsi_now > 70:
            st.markdown(f"<div class='metric-card'><b>RSI: {rsi_now:.1f}</b> — Overbought zone. Possible correction ahead.</div>", unsafe_allow_html=True)
        elif rsi_now < 30:
            st.markdown(f"<div class='metric-card'><b>RSI: {rsi_now:.1f}</b> — Oversold zone. Potential bounce opportunity.</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='metric-card'><b>RSI: {rsi_now:.1f}</b> — Neutral zone.</div>", unsafe_allow_html=True)

    # MACD
    with col_r:
        st.markdown("<div class='section-header'>MACD</div>", unsafe_allow_html=True)
        fig_macd = go.Figure()
        hist_colors = ["#3fb950" if v >= 0 else "#f85149" for v in df["MACD_hist"].fillna(0)]
        fig_macd.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="Histogram",
                                  marker_color=hist_colors, opacity=0.7))
        fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                                      line=dict(color="#58a6ff", width=1.5)))
        fig_macd.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal",
                                      line=dict(color="#f78166", width=1.5, dash="dot")))
        fig_macd.update_layout(
            height=260, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
            font=dict(color="#8b949e"), margin=dict(t=10, b=10),
            xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d")
        )
        st.plotly_chart(fig_macd, use_container_width=True)
        macd_now = df["MACD"].iloc[-1]
        sig_now  = df["MACD_signal"].iloc[-1]
        if macd_now > sig_now:
            st.markdown("<div class='metric-card'>MACD above signal — <b>Bullish momentum</b></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='metric-card'>MACD below signal — <b>Bearish momentum</b></div>", unsafe_allow_html=True)

    # Returns distribution
    st.markdown("<div class='section-header'>Daily Returns Distribution</div>", unsafe_allow_html=True)
    fig_ret = px.histogram(
        df.dropna(), x="Daily_Return", nbins=50,
        color_discrete_sequence=["#58a6ff"],
        labels={"Daily_Return": "Daily Return (%)"}
    )
    fig_ret.add_vline(x=0, line_dash="dash", line_color="#8b949e")
    fig_ret.update_layout(
        height=250, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(color="#8b949e"), margin=dict(t=10, b=10),
        xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d")
    )
    st.plotly_chart(fig_ret, use_container_width=True)

# ─── Tab 3: ML Forecast ──────────────────────────────────────────────────────────
with tab3:
    st.markdown(f"<div class='section-header'>Linear Regression Forecast — {forecast_days} Days Ahead</div>",
                unsafe_allow_html=True)

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=df.index, y=df["Close"], name="Historical Close",
        line=dict(color="#58a6ff", width=2)
    ))
    fig_fc.add_trace(go.Scatter(
        x=future_dates, y=future_prices, name="ML Forecast",
        line=dict(color="#d29922", width=2, dash="dot"),
        mode="lines+markers", marker=dict(size=5, color="#d29922")
    ))
    fig_fc.add_vrect(
        x0=df.index[-1], x1=future_dates[-1],
        fillcolor="rgba(210,153,34,0.06)", line_width=0
    )
    fig_fc.add_trace(go.Scatter(
        x=[df.index[-1], future_dates[0]],
        y=[df["Close"].iloc[-1], future_prices[0]],
        mode="lines", line=dict(color="#d29922", width=1, dash="dot"),
        showlegend=False
    ))

    fig_fc.update_layout(
        height=440, paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
        font=dict(color="#8b949e", family="IBM Plex Sans"),
        legend=dict(bgcolor="#161b22", bordercolor="#30363d"),
        margin=dict(t=10, b=10)
    )
    fig_fc.update_xaxes(gridcolor="#21262d")
    fig_fc.update_yaxes(gridcolor="#21262d")
    st.plotly_chart(fig_fc, use_container_width=True)

    # ML metrics
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "MAE",  f"${ml_metrics['MAE']:.2f}")
    metric_card(c2, "RMSE", f"${ml_metrics['RMSE']:.2f}")
    metric_card(c3, "R² Score", f"{ml_metrics['R2']:.4f}")
    forecast_return = ((future_prices[-1] - df["Close"].iloc[-1]) / df["Close"].iloc[-1]) * 100
    delta_color = "#3fb950" if forecast_return >= 0 else "#f85149"
    metric_card(c4, "Forecasted Return",
                f"{forecast_return:+.2f}%", delta=None, delta_color=delta_color)
    c4.markdown(f"<div style='color:{delta_color}; font-size:13px; text-align:center; margin-top:-10px;'>over {forecast_days} days</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
    ⚠️ <b>Disclaimer:</b> This ML forecast uses Linear Regression on historical closing prices.
    It is a simplified model for educational purposes only and <b>does not account for market sentiment,
    news, or macroeconomic factors</b>. Do not use it as financial advice.
    </div>
    """, unsafe_allow_html=True)

# ─── Tab 4: Signal Analysis ───────────────────────────────────────────────────────
with tab4:
    st.markdown("<div class='section-header'>AI Signal Summary</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style='text-align:center; padding: 28px;'>
      <div style='font-size:60px; margin-bottom:8px;'>
        {"🟢" if signal=="BUY" else "🔴" if signal=="SELL" else "🟡"}
      </div>
      <span class='{sig_class}' style='font-size:22px; padding:12px 36px;'>{signal}</span>
      <div style='color:#8b949e; margin-top:16px; font-size:14px;'>Based on RSI, MACD, MA Crossover & Bollinger Bands</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Signal Breakdown</div>", unsafe_allow_html=True)
    for r in reasons:
        st.markdown(f"<div class='metric-card'>{r}</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Volatility & Risk</div>", unsafe_allow_html=True)
    volatility = df["Daily_Return"].std()
    sharpe_approx = (df["Daily_Return"].mean() / volatility) * np.sqrt(252) if volatility > 0 else 0
    max_drawdown = ((df["Close"] / df["Close"].cummax()) - 1).min() * 100

    v1, v2, v3 = st.columns(3)
    metric_card(v1, "Daily Volatility", f"{volatility:.2f}%")
    metric_card(v2, "Sharpe (Approx)", f"{sharpe_approx:.2f}")
    metric_card(v3, "Max Drawdown", f"{max_drawdown:.2f}%",
                delta_color="#f85149" if max_drawdown < -20 else "#d29922")

# ─── Tab 5: Company Info ──────────────────────────────────────────────────────────
with tab5:
    if not info:
        st.warning("Company information not available.")
    else:
        st.markdown("<div class='section-header'>About</div>", unsafe_allow_html=True)
        desc = info.get("longBusinessSummary", "No description available.")
        st.markdown(f"<div class='info-box'>{desc[:800]}{'...' if len(desc) > 800 else ''}</div>",
                    unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Fundamental Data</div>", unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)

        def safe(key, fmt=None):
            v = info.get(key, None)
            if v is None or v == "N/A":
                return "—"
            if fmt == "B":
                return f"${v/1e9:.2f}B"
            if fmt == "%":
                return f"{v*100:.2f}%"
            if fmt == "x":
                return f"{v:.2f}x"
            return str(v)

        with f1:
            metric_card(f1, "Market Cap",   safe("marketCap", "B"))
            metric_card(f1, "P/E Ratio",    safe("trailingPE", "x"))
            metric_card(f1, "EPS (TTM)",    f"${info.get('trailingEps','—')}")
        with f2:
            metric_card(f2, "Revenue (TTM)", safe("totalRevenue", "B"))
            metric_card(f2, "Gross Margin",  safe("grossMargins", "%"))
            metric_card(f2, "Dividend Yield",safe("dividendYield", "%"))
        with f3:
            metric_card(f3, "Beta",          safe("beta", "x"))
            metric_card(f3, "Avg Volume",    f"{info.get('averageVolume', 0)/1e6:.2f}M")
            metric_card(f3, "Float Shares",  safe("floatShares", "B"))
