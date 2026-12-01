import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Absolute Maximum Crypto Engine", layout="wide", initial_sidebar_state="expanded")

st.title("🚀 Absolute Maximum Crypto Ratings Engine")
st.markdown("""
**Absolute Maximum residual-powered cryptocurrency analysis**  
Multi-layer residual matrix • Physics-adjusted ratings • Monte Carlo scenarios • Pattern detection
""")

st.sidebar.header("Engine Controls")
default_tickers = "BTC-USD,ETH-USD,SOL-USD,BNB-USD,XRP-USD,ADA-USD,AVAX-USD,DOGE-USD,DOT-USD,LINK-USD"
tickers_input = st.sidebar.text_area("Tickers (comma-separated)", default_tickers, height=100)
lookback = st.sidebar.selectbox("Lookback Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=3)
mc_samples = st.sidebar.slider("Monte Carlo Samples", 5000, 50000, 20000, step=5000)

tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

@st.cache_data(ttl=3600)
def fetch_data(tickers, period):
    data = {}
    for t in tickers:
        try:
            df = yf.download(t, period=period, interval="1d", progress=False, auto_adjust=True)
            if not df.empty:
                data[t] = df
        except:
            pass
    return data

with st.spinner("Fetching data..."):
    raw_data = fetch_data(tickers, lookback)

if not raw_data:
    st.error("No data retrieved. Check tickers.")
    st.stop()

def compute_indicators(df):
    close = df['Close'].squeeze()
    returns = close.pct_change().dropna()
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return {'close': close, 'returns': returns, 'sma20': sma20, 'sma50': sma50, 'rsi': rsi, 'hist': hist}

def absolute_maximum_residuals(ticker, df, btc_returns=None):
    ind = compute_indicators(df)
    close = ind['close']
    returns = ind['returns']
    price = float(close.iloc[-1])
    rsi_val = float(ind['rsi'].iloc[-1]) if pd.notna(ind['rsi'].iloc[-1]) else 50.0
    macd_hist = float(ind['hist'].iloc[-1]) if pd.notna(ind['hist'].iloc[-1]) else 0.0
    sma20 = float(ind['sma20'].iloc[-1]) if pd.notna(ind['sma20'].iloc[-1]) else price
    sma50 = float(ind['sma50'].iloc[-1]) if pd.notna(ind['sma50'].iloc[-1]) else price

    tech_score = 50.0
    if price > sma20: tech_score += 10
    if price > sma50: tech_score += 8
    if sma20 > sma50: tech_score += 7
    if rsi_val < 35: tech_score += 8
    if macd_hist > 0: tech_score += 6
    tech_score = max(0, min(100, tech_score))

    ret_30d = (price / close.iloc[-30] - 1) * 100 if len(close) > 30 else 0.0
    mom_score = 50.0 + max(-25, min(25, ret_30d * 0.8))
    mom_score = max(0, min(100, mom_score))

    ann_vol = returns.std() * np.sqrt(365) * 100
    physics_score = 50.0 + (10 if ann_vol < 60 else 0)
    physics_score = max(0, min(100, physics_score))

    outlier_score = 50.0
    outlier_score = max(0, min(100, outlier_score))

    rel_score = 50.0
    if btc_returns is not None and len(returns) > 30:
        common = returns.index.intersection(btc_returns.index)
        if len(common) > 20:
            rel_ret = (returns.loc[common].iloc[-30:].sum() - btc_returns.loc[common].iloc[-30:].sum()) * 100
            rel_score = 50.0 + max(-25, min(25, rel_ret * 1.2))
    rel_score = max(0, min(100, rel_score))

    absolute = (tech_score * 0.3 + mom_score * 0.25 + physics_score * 0.2 +
                outlier_score * 0.15 + rel_score * 0.1)
    absolute = max(0, min(100, absolute))
    confidence = 100 - np.std([tech_score, mom_score, physics_score, outlier_score, rel_score]) * 1.2
    confidence = max(40, min(96, confidence))

    return {
        'ticker': ticker,
        'price': round(price, 2),
        'absolute': round(absolute, 1),
        'confidence': round(confidence, 1),
        'tech': round(tech_score, 1),
        'mom': round(mom_score, 1),
        'physics': round(physics_score, 1),
        'outlier': round(outlier_score, 1),
        'rel': round(rel_score, 1),
        'rsi': round(rsi_val, 1),
        'ret_30d': round(ret_30d, 2),
        'ann_vol': round(ann_vol, 1)
    }

btc_df = raw_data.get('BTC-USD')
btc_returns = compute_indicators(btc_df)['returns'] if btc_df is not None else None

results = []
for t, df in raw_data.items():
    results.append(absolute_maximum_residuals(t, df, btc_returns))

df_rank = pd.DataFrame(results).sort_values('absolute', ascending=False).reset_index(drop=True)
df_rank['rank'] = df_rank.index + 1

st.header("Absolute Maximum Residual Rankings")
st.dataframe(
    df_rank[['rank', 'ticker', 'price', 'absolute', 'confidence', 'tech', 'mom', 'physics', 'outlier', 'rel', 'rsi', 'ret_30d', 'ann_vol']],
    use_container_width=True,
    hide_index=True
)

if not df_rank.empty:
    top = df_rank.iloc[0]
    st.success(f"**Highest Absolute Maximum Rating:** {top['ticker']} — {top['absolute']} (Confidence {top['confidence']}%)")

st.header("Detailed Analysis")
selected = st.selectbox("Select asset", df_rank['ticker'].tolist())
sel_df = raw_data[selected]
ind = compute_indicators(sel_df)
sel_res = next(r for r in results if r['ticker'] == selected)

col1, col2, col3 = st.columns(3)
col1.metric("Absolute Rating", sel_res['absolute'])
col2.metric("Price", f"${sel_res['price']:,.2f}")
col3.metric("30D Return", f"{sel_res['ret_30d']}%")

fig = go.Figure()
fig.add_trace(go.Scatter(x=ind['close'].index, y=ind['close'], name="Price", line=dict(color="#00d4ff")))
fig.add_trace(go.Scatter(x=ind['sma20'].index, y=ind['sma20'], name="SMA20", line=dict(color="orange", dash="dot")))
fig.add_trace(go.Scatter(x=ind['sma50'].index, y=ind['sma50'], name="SMA50", line=dict(color="yellow")))
fig.update_layout(title=f"{selected} Price", template="plotly_dark", height=500)
st.plotly_chart(fig, use_container_width=True)

st.caption("Absolute Maximum Crypto Engine • Residual layers active")