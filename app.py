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
