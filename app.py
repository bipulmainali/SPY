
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

