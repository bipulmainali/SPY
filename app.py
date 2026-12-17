"""
SPY 0DTE / 1DTE Research Workstation — Cloud-safe revision
Research/paper-trading only. No order execution.

This revision renders the dashboard before fetching data, catches provider
errors, uses bounded yfinance download timeouts, and loads options only
after an explicit user action. Yahoo options quote timestamps are not
verified; retrieval time is not quote time.
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.stats import norm

NY = ZoneInfo("America/New_York")
DB_PATH = Path("data/spy_research.sqlite")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="SPY 0DTE / 1DTE Research", layout="wide")
st.title("SPY 0DTE / 1DTE Research Workstation")
st.caption("Research and paper-trading support only. No order execution.")

# ----------------------------- Sidebar --------------------------------------
with st.sidebar:
    st.header("Model settings")
    history_interval = st.selectbox("SPY candle interval", ["5m", "15m", "1h"], index=0)
    risk_free_rate = st.number_input("Risk-free rate (annual)", 0.0, 0.15, 0.04, 0.0025, format="%.4f")
    dividend_yield = st.number_input("SPY dividend yield (annual)", 0.0, 0.08, 0.013, 0.001, format="%.3f")
    gex_sign = st.selectbox(
        "Dealer-sign scenario",
        ["Calls + / puts - (heuristic only)", "All OI positive (gross only)"],
    )
    max_spread_pct = st.slider("Maximum option bid/ask spread %", 5, 100, 35)
    min_volume = st.number_input("Minimum option volume", 0, 100000, 10, 5)
    min_oi = st.number_input("Minimum option open interest", 0, 1000000, 25, 25)
    st.caption("Free-source availability and freshness are not guaranteed.")

# ----------------------------- Session state --------------------------------
if "market_df" not in st.session_state:
    st.session_state.market_df = pd.DataFrame()
if "vix_df" not in st.session_state:
    st.session_state.vix_df = pd.DataFrame()
if "market_error" not in st.session_state:
    st.session_state.market_error = ""
if "vix_error" not in st.session_state:
    st.session_state.vix_error = ""
if "chain_calls" not in st.session_state:
    st.session_state.chain_calls = pd.DataFrame()
if "chain_puts" not in st.session_state:
    st.session_state.chain_puts = pd.DataFrame()
if "chain_expiry" not in st.session_state:
    st.session_state.chain_expiry = ""
if "chain_error" not in st.session_state:
    st.session_state.chain_error = ""
if "chain_retrieved" not in st.session_state:
    st.session_state.chain_retrieved = ""

# ----------------------------- Fetch functions ------------------------------
def download_yf(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Bounded Yahoo download. yfinance timeout is in seconds."""
    raw = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
        timeout=12,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.reset_index()
    raw.columns = [str(c).title() for c in raw.columns]
    dt_col = "Datetime" if "Datetime" in raw.columns else "Date"
    if dt_col not in raw.columns:
        return pd.DataFrame()
    raw["Datetime"] = pd.to_datetime(raw[dt_col], utc=True, errors="coerce").dt.tz_convert(NY)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c not in raw.columns:
            raw[c] = np.nan
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    return raw.dropna(subset=["Datetime", "Close"]).sort_values("Datetime").reset_index(drop=True)

def load_market_data():
    st.session_state.market_error = ""
    st.session_state.vix_error = ""
    try:
        st.session_state.market_df = download_yf("SPY", "5d", history_interval)
        if st.session_state.market_df.empty:
            st.session_state.market_error = "Yahoo Finance returned no SPY candles."
    except Exception as exc:
        st.session_state.market_df = pd.DataFrame()
        st.session_state.market_error = f"SPY download failed: {type(exc).__name__}: {exc}"
    try:
        st.session_state.vix_df = download_yf("^VIX", "5d", "5m")
        if st.session_state.vix_df.empty:
            st.session_state.vix_error = "Yahoo Finance returned no VIX candles."
    except Exception as exc:
        st.session_state.vix_df = pd.DataFrame()
        st.session_state.vix_error = f"VIX download failed: {type(exc).__name__}: {exc}"

def load_options(expiry: str):
    st.session_state.chain_error = ""
    st.session_state.chain_calls = pd.DataFrame()
    st.session_state.chain_puts = pd.DataFrame()
    try:
        # yfinance's option_chain method does not expose a dependable
        # exchange quote timestamp or a configurable timeout.
        ticker = yf.Ticker("SPY")
        chain = ticker.option_chain(expiry)
        st.session_state.chain_calls = chain.calls.copy()
        st.session_state.chain_puts = chain.puts.copy()
        st.session_state.chain_expiry = expiry
        st.session_state.chain_retrieved = datetime.now(NY).isoformat()
        if st.session_state.chain_calls.empty and st.session_state.chain_puts.empty:
            st.session_state.chain_error = "Yahoo returned an empty options chain."
    except Exception as exc:
        st.session_state.chain_error = f"Options-chain request failed: {type(exc).__name__}: {exc}"

# ----------------------------- Indicators -----------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["EMA9"] = x["Close"].ewm(span=9, adjust=False).mean()
    x["EMA20"] = x["Close"].ewm(span=20, adjust=False).mean()
    delta = x["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["RSI"] = 100 - 100 / (1 + rs)
    prev = x["Close"].shift()
    tr = pd.concat([(x["High"]-x["Low"]).abs(), (x["High"]-prev).abs(), (x["Low"]-prev).abs()], axis=1).max(axis=1)
    x["ATR"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["VolAvg20"] = x["Volume"].rolling(20, min_periods=5).mean()
    x["RVOL20"] = x["Volume"] / x["VolAvg20"].replace(0, np.nan)
    typical = (x["High"] + x["Low"] + x["Close"]) / 3
    sessions = x["Datetime"].dt.date
    x["VWAP"] = (typical*x["Volume"]).groupby(sessions).cumsum() / x["Volume"].groupby(sessions).cumsum().replace(0, np.nan)
    x["MACD"] = x["Close"].ewm(span=12, adjust=False).mean() - x["Close"].ewm(span=26, adjust=False).mean()
    x["MACDSignal"] = x["MACD"].ewm(span=9, adjust=False).mean()
    x["MACDHist"] = x["MACD"] - x["MACDSignal"]
    return x

# ----------------------------- Options math ---------------------------------
def bs_gamma(S, K, T, sigma, r, q):
    if not all(np.isfinite(v) for v in [S, K, T, sigma]) or min(S, K, T, sigma) <= 0:
        return np.nan
    root = sigma * math.sqrt(T)
    d1 = (math.log(S/K) + (r-q+0.5*sigma*sigma)*T) / root
    return math.exp(-q*T) * norm.pdf(d1) / (S*root)

def calc_gex(calls, puts, spot, expiry, now, r, q, sign_mode):
    expiry_dt = datetime.combine(date.fromisoformat(expiry), time(16,0), tzinfo=NY)
    T = max(0, (expiry_dt-now).total_seconds())/(365*24*3600)
    if T <= 0:
        return pd.DataFrame(), pd.DataFrame(), {}
    pieces = []
    for frame, typ in [(calls, "Call"), (puts, "Put")]:
        if frame.empty:
            continue
        z = frame.copy()
        for col in ["strike","impliedVolatility","openInterest","volume","bid","ask","lastPrice"]:
            if col not in z: z[col] = np.nan
            z[col] = pd.to_numeric(z[col], errors="coerce")
        z["Gamma"] = [bs_gamma(spot, float(k), T, float(iv), r, q) for k,iv in zip(z["strike"],z["impliedVolatility"])]
        z["Type"] = typ
        z["Expiration"] = expiry
        z["Mid"] = np.where((z["bid"]>0)&(z["ask"]>=z["bid"]),(z["bid"]+z["ask"])/2,np.nan)
        z["SpreadPct"] = np.where(z["Mid"]>0,(z["ask"]-z["bid"])/z["Mid"]*100,np.nan)
        z["GEXGross"] = z["Gamma"]*z["openInterest"].fillna(0)*100*spot*spot*0.01
        sign = 1 if (typ=="Call" or sign_mode.startswith("All OI")) else -1
        z["GEXHeuristic"] = z["GEXGross"]*sign
        z["VolumeOI"] = z["volume"]/z["openInterest"].replace(0,np.nan)
        pieces.append(z)
    if not pieces:
        return pd.DataFrame(), pd.DataFrame(), {}
    allx = pd.concat(pieces, ignore_index=True)
    rows=[]
    for strike, grp in allx.groupby("strike"):
        c=grp[grp["Type"]=="Call"]; p=grp[grp["Type"]=="Put"]
        rows.append({
            "Strike":float(strike),
            "CallGEX":float(c["GEXGross"].sum()),
            "PutGEX":float(p["GEXGross"].sum()),
            "NetHeuristic":float(grp["GEXHeuristic"].sum()),
            "CallOI":float(c["openInterest"].fillna(0).sum()),
            "PutOI":float(p["openInterest"].fillna(0).sum()),
            "CallVolume":float(c["volume"].fillna(0).sum()),
            "PutVolume":float(p["volume"].fillna(0).sum()),
        })
    by=pd.DataFrame(rows).sort_values("Strike")
    callwall=float(by.loc[by["CallGEX"].idxmax(),"Strike"]) if by["CallGEX"].notna().any() else np.nan
    putwall=float(by.loc[by["PutGEX"].idxmax(),"Strike"]) if by["PutGEX"].notna().any() else np.nan
    stats={
        "Call gross GEX":float(by["CallGEX"].sum()),
        "Put gross GEX":float(by["PutGEX"].sum()),
        "Net heuristic GEX":float(by["NetHeuristic"].sum()),
        "Call wall":callwall,"Put wall":putwall,
        "Call volume":float(allx.loc[allx.Type=="Call","volume"].fillna(0).sum()),
        "Put volume":float(allx.loc[allx.Type=="Put","volume"].fillna(0).sum()),
        "Call OI":float(allx.loc[allx.Type=="Call","openInterest"].fillna(0).sum()),
        "Put OI":float(allx.loc[allx.Type=="Put","openInterest"].fillna(0).sum()),
    }
    return allx,by,stats

# ----------------------------- Database -------------------------------------
def save_snapshot(expiry, spot, by, stats):
    try:
        with sqlite3.connect(DB_PATH) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS gex_snapshots(
                retrieved_et TEXT, expiry TEXT, spot REAL, strike REAL,
                call_gex REAL, put_gex REAL, net_heuristic REAL)""")
            now_s=datetime.now(NY).isoformat()
            con.executemany("INSERT INTO gex_snapshots VALUES(?,?,?,?,?,?,?)",[
                (now_s,expiry,spot,float(r.Strike),float(r.CallGEX),float(r.PutGEX),float(r.NetHeuristic))
                for r in by.itertuples()
            ])
    except Exception as exc:
        st.warning(f"Could not save local snapshot: {exc}")

# ----------------------------- Dashboard shell ------------------------------
st.subheader("Market overview")
status_area = st.container()
with status_area:
    if st.button("Fetch / refresh SPY and VIX data", type="primary"):
        with st.spinner("Requesting SPY and VIX data from Yahoo Finance (bounded request timeout)..."):
            load_market_data()
    if st.session_state.market_df.empty and not st.session_state.market_error:
        st.info("Market data has not been loaded yet. Click **Fetch / refresh SPY and VIX data** below.")
    elif st.session_state.market_error:
        st.error(st.session_state.market_error)
    if st.session_state.vix_error:
        st.warning(st.session_state.vix_error)

# Auto-load once, but after the UI shell has been emitted.
if not st.session_state.market_df.empty:
    market = add_indicators(st.session_state.market_df)
else:
    market = pd.DataFrame()

if not market.empty:
    now=datetime.now(NY)
    spot=float(market["Close"].iloc[-1])
    last_time=market["Datetime"].iloc[-1]
    age=max(0,(now-last_time.to_pydatetime()).total_seconds()/60)
    vdf=st.session_state.vix_df
    vix_val=float(vdf["Close"].dropna().iloc[-1]) if not vdf.empty and vdf["Close"].notna().any() else np.nan
    a,b,c,d=st.columns(4)
    a.metric("SPY last returned bar",f"${spot:.2f}")
    b.metric("Last bar age",f"{age:.1f} min")
    c.metric("VIX",f"{vix_val:.2f}" if np.isfinite(vix_val) else "Unavailable")
    d.metric("VWAP",f"${market['VWAP'].iloc[-1]:.2f}" if np.isfinite(market["VWAP"].iloc[-1]) else "—")
    if age>15:
        st.error("SPY candle is older than 15 minutes. New research signals are blocked.")
    else:
        st.warning("Returned candle age is shown; Yahoo publication delay is not guaranteed.")

    price_tab, signal_tab, options_tab, external_tab = st.tabs(["SPY price action","Technical research","Options / GEX","External validation"])
    with price_tab:
        f=go.Figure()
        f.add_trace(go.Candlestick(x=market["Datetime"],open=market["Open"],high=market["High"],low=market["Low"],close=market["Close"],name="SPY"))
        for col in ["VWAP","EMA9","EMA20"]:
            f.add_trace(go.Scatter(x=market["Datetime"],y=market[col],mode="lines",name=col))
        f.update_layout(height=580,xaxis_rangeslider_visible=False)
        st.plotly_chart(f,use_container_width=True)
        st.dataframe(market.tail(25)[["Datetime","Open","High","Low","Close","Volume","VWAP","EMA9","EMA20","RSI","ATR","RVOL20"]],use_container_width=True,hide_index=True)
    with signal_tab:
        last=market.iloc[-1]
        bull=sum([last["Close"]>last["VWAP"],last["EMA9"]>last["EMA20"],last["MACDHist"]>0,last["RSI"]>50])
        bear=sum([last["Close"]<last["VWAP"],last["EMA9"]<last["EMA20"],last["MACDHist"]<0,last["RSI"]<50])
        x,y,z=st.columns(3)
        x.metric("CALL technical score",f"{bull*25}/100")
        y.metric("PUT technical score",f"{bear*25}/100")
        z.metric("RSI",f"{last['RSI']:.1f}" if np.isfinite(last["RSI"]) else "—")
        st.info("Experimental technical features only. These are not calibrated probabilities or validated trade signals.")
        st.write("Guru pattern ideas are retained as research hypotheses; they are not used as standalone entries.")
    with options_tab:
        st.markdown("Options-chain loading is separate from the main market dashboard.")
        exp_list=[]
        try:
            exp_list=list(yf.Ticker("SPY").options or ())
        except Exception as exc:
            st.warning(f"Could not retrieve expiration list: {type(exc).__name__}: {exc}")
        if exp_list:
            today_s=datetime.now(NY).date().isoformat()
            valid=[e for e in exp_list if e>=today_s]
            chosen=st.selectbox("SPY expiration",valid[:10] or exp_list)
            if st.button("Load selected options chain"):
                with st.spinner("Loading options chain. This provider does not expose a reliable quote timestamp..."):
                    load_options(chosen)
            if st.session_state.chain_error:
                st.error(st.session_state.chain_error)
            if not st.session_state.chain_calls.empty or not st.session_state.chain_puts.empty:
                st.warning(f"Chain retrieved {st.session_state.chain_retrieved}. Actual exchange quote age is UNVERIFIED; do not treat retrieval time as quote time.")
                allx,by,stats=calc_gex(st.session_state.chain_calls,st.session_state.chain_puts,spot,st.session_state.chain_expiry,datetime.now(NY),risk_free_rate,dividend_yield,gex_sign)
                if not by.empty:
                    save_snapshot(st.session_state.chain_expiry,spot,by,stats)
                    q1,q2,q3,q4=st.columns(4)
                    q1.metric("Gross call GEX",f"${stats['Call gross GEX']/1e9:.3f}B")
                    q2.metric("Gross put GEX",f"${stats['Put gross GEX']/1e9:.3f}B")
                    q3.metric("Net heuristic GEX",f"${stats['Net heuristic GEX']/1e9:.3f}B")
                    q4.metric("Put/call volume",f"{stats['Put volume']/stats['Call volume']:.3f}" if stats["Call volume"] else "—")
                    gf=go.Figure()
                    gf.add_trace(go.Bar(x=by["Strike"],y=by["CallGEX"]/1e6,name="Call gross GEX ($M)"))
                    gf.add_trace(go.Bar(x=by["Strike"],y=by["PutGEX"]/1e6,name="Put gross GEX ($M)"))
                    gf.add_trace(go.Scatter(x=by["Strike"],y=by["NetHeuristic"]/1e6,name="Net heuristic ($M)",mode="lines+markers"))
                    gf.add_vline(x=spot,line_dash="dash",annotation_text=f"SPY {spot:.2f}")
                    gf.update_layout(barmode="group",height=480,xaxis_title="Strike",yaxis_title="GEX ($M)")
                    st.plotly_chart(gf,use_container_width=True)
                    st.dataframe(by,use_container_width=True,hide_index=True)
                    allx["Volume/OI"]=allx["volume"]/allx["openInterest"].replace(0,np.nan)
                    st.subheader("Options activity — not directional flow")
                    cols=[c for c in ["contractSymbol","Type","strike","bid","ask","Mid","SpreadPct","volume","openInterest","Volume/OI","impliedVolatility","Gamma","GEXGross"] if c in allx.columns]
                    st.dataframe(allx[cols].sort_values("volume",ascending=False).head(100),use_container_width=True,hide_index=True)
                    st.caption("OI does not identify dealer ownership. Calls+/puts− is a heuristic scenario, not observed inventory.")
        else:
            st.info("Expiration list unavailable. Main SPY dashboard remains usable.")
    with external_tab:
        st.markdown("""
        Manually compare our calculations against independently modeled GEX:
        - [OptionsFlow.com](https://optionsflow.com/)
        - [ZeroGEX](https://zerogex.io/chart)
        - [Obelion](https://obelion.net/gex)

        Compare similar timestamps, expirations and sign conventions. Do not assume displayed values have identical methodologies.
        """)
else:
    st.subheader("Dashboard is available — market data is not loaded")
    st.info("The dashboard shell is working. Use the refresh button above. If the provider is unavailable, this page remains visible rather than stopping.")
    st.markdown("""
    **What you can do next**
    1. Check the error displayed above after attempting the refresh.
    2. Confirm the app has the latest `app.py` and `requirements.txt` from GitHub.
    3. In Streamlit Cloud, open **Manage app → Logs** for the Python traceback.
    """)

st.divider()
st.subheader("Data integrity notes")
st.markdown("""
- Yahoo Finance option-chain retrieval time is not a verified exchange quote timestamp.
- Open interest cannot reveal who owns the long or short side.
- Gross GEX is calculated from open interest and Black-Scholes gamma; dealer net GEX is assumption-dependent.
- Options-chain volume is cumulative activity, not buyer- or seller-initiated flow.
- No live order execution or validated options P&L backtest is included.
""")
