import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Absolute Maximum Crypto Engine", layout="wide", initial_sidebar_state="expanded")

st.title("🚀 Absolute Maximum Crypto Ratings Engine")
st.markdown("""
**Absolute Maximum residual-powered cryptocurrency analysis**  
Multi-layer residual matrix • Physics-adjusted ratings • Monte Carlo scenarios • Pattern detection • Probability-weighted outcomes  
Engineered with the same Absolute Maximum residual architecture as the horse racing system — adapted for 24/7 crypto markets.
""")

# ==================== SIDEBAR ====================
st.sidebar.header("Engine Controls")
default_tickers = "BTC-USD,ETH-USD,SOL-USD,BNB-USD,XRP-USD,ADA-USD,AVAX-USD,DOGE-USD,DOT-USD,LINK-USD"
tickers_input = st.sidebar.text_area("Tickers (comma-separated)", default_tickers, height=100)
lookback = st.sidebar.selectbox("Lookback Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
mc_samples = st.sidebar.slider("Monte Carlo Samples", 5000, 100000, 25000, step=5000)
risk_free = st.sidebar.number_input("Risk-free rate (annual %)", 0.0, 10.0, 4.5) / 100
st.sidebar.markdown("---")
st.sidebar.info("Absolute Maximum residual layers active: Technical • Momentum • Physics/Volatility • Outlier Continuum • Relative-to-BTC • Market Residual")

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

with st.spinner("Fetching Absolute Maximum data..."):
    raw_data = fetch_data(tickers, lookback)

if not raw_data:
    st.error("No data retrieved. Check tickers.")
    st.stop()

def compute_indicators(df):
    close = df['Close'].squeeze()
    volume = df['Volume'].squeeze()
    high = df['High'].squeeze()
    low = df['Low'].squeeze()
    
    returns = close.pct_change().dropna()
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    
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
    
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    vol_sma = volume.rolling(20).mean()
    
    return {
        'close': close, 'returns': returns, 'volume': volume,
        'sma20': sma20, 'sma50': sma50, 'sma200': sma200,
        'rsi': rsi, 'macd': macd, 'signal': signal, 'hist': hist,
        'bb_upper': bb_upper, 'bb_lower': bb_lower, 'atr': atr, 'vol_sma': vol_sma
    }

def absolute_maximum_residuals(ticker, df, btc_returns=None):
    ind = compute_indicators(df)
    close = ind['close']
    returns = ind['returns']
    
    price = close.iloc[-1]
    rsi_val = ind['rsi'].iloc[-1]
    macd_hist = ind['hist'].iloc[-1]
    sma20 = ind['sma20'].iloc[-1]
    sma50 = ind['sma50'].iloc[-1]
    atr_pct = (ind['atr'].iloc[-1] / price) * 100
    vol_ratio = ind['volume'].iloc[-1] / ind['vol_sma'].iloc[-1]
    bb_pos = (price - ind['bb_lower'].iloc[-1]) / (ind['bb_upper'].iloc[-1] - ind['bb_lower'].iloc[-1] + 1e-9)
    
    tech_score = 50
    if price > sma20: tech_score += 10
    if price > sma50: tech_score += 8
    if sma20 > sma50: tech_score += 7
    if 30 < rsi_val < 70: tech_score += 5
    if rsi_val < 35: tech_score += 8
    if macd_hist > 0: tech_score += 6
    if bb_pos < 0.2: tech_score += 6
    tech_score = np.clip(tech_score, 0, 100)
    
    ret_30d = (price / close.iloc[-30] - 1) * 100 if len(close) > 30 else 0
    ret_90d = (price / close.iloc[-90] - 1) * 100 if len(close) > 90 else 0
    mom_score = 50 + np.clip(ret_30d * 0.8, -25, 25) + np.clip(ret_90d * 0.3, -15, 15)
    mom_score = np.clip(mom_score, 0, 100)
    
    ann_vol = returns.std() * np.sqrt(365) * 100
    physics_score = 50
    if atr_pct < 5: physics_score += 10
    if ann_vol < 60: physics_score += 8
    physics_score += np.clip(vol_ratio * 5, -10, 15)
    physics_score = np.clip(physics_score, 0, 100)
    
    z_score = (ret_30d - returns.mean() * 30) / (returns.std() * np.sqrt(30) + 1e-9)
    outlier_score = 50 + np.clip(-z_score * 8, -20, 25)
    outlier_score = np.clip(outlier_score, 0, 100)
    
    rel_score = 50
    if btc_returns is not None and len(returns) > 30:
        common = returns.index.intersection(btc_returns.index)
        if len(common) > 20:
            rel_ret = (returns.loc[common].iloc[-30:].sum() - btc_returns.loc[common].iloc[-30:].sum()) * 100
            rel_score = 50 + np.clip(rel_ret * 1.2, -25, 25)
    rel_score = np.clip(rel_score, 0, 100)
    
    weights = {'tech': 0.28, 'mom': 0.22, 'physics': 0.18, 'outlier': 0.17, 'rel': 0.15}
    composite = (tech_score * weights['tech'] + mom_score * weights['mom'] +
                 physics_score * weights['physics'] + outlier_score * weights['outlier'] +
                 rel_score * weights['rel'])
    
    scores = [tech_score, mom_score, physics_score, outlier_score, rel_score]
    confidence = 100 - np.std(scores) * 1.2
    confidence = np.clip(confidence, 40, 96)
    
    return {
        'ticker': ticker, 'price': price, 'tech': round(tech_score, 1),
        'mom': round(mom_score, 1), 'physics': round(physics_score, 1),
        'outlier': round(outlier
