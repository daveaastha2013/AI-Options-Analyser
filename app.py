import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from data_engine.yfinance_client import fetch_stock_quote, fetch_risk_free_rate
from agent_engine.orchestrator import run_agentic_pipeline
from config import DEFAULT_GROQ_MODEL, DEFAULT_RISK_FREE_RATE

# Streamlit Page Config
st.set_page_config(
    page_title="Quant Options Research & Risk Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for clean, readable layout
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

# Title & Subtitle
st.markdown('<div class="main-header">📈 Agentic Quantitative Options Research & Risk Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Combining Black-Scholes-Merton Quant Modeling, Volatility Skew, 5 Analytical Greeks, and 3-Agent Groq AI Intelligence</div>', unsafe_allow_html=True)

# --- SIDEBAR CONFIGURATION ---
st.sidebar.header("⚙️ Market Settings")

ticker_options = {
    "Apple (AAPL)": "AAPL",
    "NVIDIA (NVDA)": "NVDA",
    "Tesla (TSLA)": "TSLA",
    "Microsoft (MSFT)": "MSFT",
    "Amazon (AMZN)": "AMZN",
    "Other (Custom Ticker)": "OTHER"
}

selected_ticker_label = st.sidebar.selectbox("Stock Ticker", options=list(ticker_options.keys()), index=0)

if ticker_options[selected_ticker_label] == "OTHER":
    ticker_input = st.sidebar.text_input("Custom Ticker Symbol", value="GOOGL").strip().upper()
else:
    ticker_input = ticker_options[selected_ticker_label]

# Fetch stock quote to populate expiration dates
try:
    quote_info = fetch_stock_quote(ticker_input)
    expirations = quote_info.get("expirations", [])
    default_spot = quote_info.get("spot_price", 100.0)
    company_name = quote_info.get("company_name", ticker_input)
except Exception as e:
    st.sidebar.error(f"Error fetching ticker '{ticker_input}': {e}")
    quote_info = {"spot_price": 100.0, "company_name": ticker_input, "dividend_yield": 0.0}
    expirations = []
    default_spot = 100.0
    company_name = ticker_input

if expirations:
    selected_exp = st.sidebar.selectbox("Expiration Date", options=expirations, index=0)
else:
    selected_exp = st.sidebar.text_input("Expiration Date (YYYY-MM-DD)", value="2026-09-18")

# Risk Free Rate
try:
    default_r = fetch_risk_free_rate()
except Exception:
    default_r = DEFAULT_RISK_FREE_RATE

r_override_pct = st.sidebar.number_input(
    "Risk-Free Rate r (%)",
    min_value=0.0,
    max_value=20.0,
    value=round(default_r * 100, 2),
    step=0.10,
    help="Fetched from 13-week T-Bill yield (^IRX) by default."
)
r_override = r_override_pct / 100.0

run_analysis = st.sidebar.button("🚀 Run Analysis & Agents", type="primary", use_container_width=True)

# Main container execution
if run_analysis or "pipeline_results" in st.session_state:
    if run_analysis:
        with st.spinner(f"Fetching options data & running 3-Agent pipeline for {ticker_input}..."):
            try:
                results = run_agentic_pipeline(
                    ticker_symbol=ticker_input,
                    expiration_date=selected_exp,
                    r_override=r_override
                )
                st.session_state["pipeline_results"] = results
                st.session_state["active_ticker"] = ticker_input
            except Exception as e:
                st.error(f"Failed to execute quantitative agent pipeline: {e}")
                st.stop()

    res = st.session_state.get("pipeline_results")
    if res:
        market_data = res["market_data"]
        df = res["options_df"]
        spot_price = market_data["spot_price"]
        days_to_exp = market_data["days_to_expiration"]
        div_yield = market_data["dividend_yield"]

        # Top Metric Banner
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Stock Symbol", market_data['symbol'], company_name)
        col2.metric("Spot Price ($S$)", f"${spot_price:.2f}")
        col3.metric("Expiration Date", market_data['expiration_date'], f"{days_to_exp} Days")
        col4.metric("Risk-Free Rate ($r$)", f"{market_data['risk_free_rate']*100:.2f}%")
        col5.metric("Dividend Yield ($q$)", f"{div_yield*100:.2f}%")

        st.markdown("---")

        # Create Tabbed Interface for 4 Dashboard Sections
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Options & 5 Greeks Table",
            "📉 Volatility Smile",
            "🔥 Stress-Test Matrix",
            "🧠 AI Risk Intelligence Report"
        ])

        # --- SECTION 1: OPTIONS & 5 GREEKS TABLE ---
        with tab1:
            st.subheader("Options Chain & Analytical 5 Greeks Table")
            col_filter1, col_filter2 = st.columns([1, 2])
            with col_filter1:
                opt_type_filter = st.radio("Option Type Filter", ["All", "Call", "Put"], horizontal=True)
            with col_filter2:
                strike_min = float(df["strike"].min())
                strike_max = float(df["strike"].max())
                selected_strike_range = st.slider(
                    "Filter Strike Price Range",
                    min_value=strike_min,
                    max_value=strike_max,
                    value=(max(strike_min, spot_price * 0.75), min(strike_max, spot_price * 1.25))
                )

            filtered_df = df[(df["strike"] >= selected_strike_range[0]) & (df["strike"] <= selected_strike_range[1])].copy()
            if opt_type_filter != "All":
                filtered_df = filtered_df[filtered_df["optionType"] == opt_type_filter.lower()]

            display_cols = [
                "strike", "optionType", "bid", "ask", "mid", "bsmPrice",
                "volume", "openInterest", "impliedVolatility",
                "delta", "gamma", "vega", "theta", "rho", "inTheMoney"
            ]

            # Format IV as percentage for display
            filtered_df_disp = filtered_df[display_cols].copy()
            filtered_df_disp["impliedVolatility"] = (filtered_df_disp["impliedVolatility"] * 100).round(2).astype(str) + "%"

            st.dataframe(
                filtered_df_disp,
                column_config={
                    "strike": st.column_config.NumberColumn("Strike ($K$)", format="$%.2f"),
                    "optionType": st.column_config.TextColumn("Type"),
                    "bid": st.column_config.NumberColumn("Bid", format="$%.2f"),
                    "ask": st.column_config.NumberColumn("Ask", format="$%.2f"),
                    "mid": st.column_config.NumberColumn("Mid Price", format="$%.2f"),
                    "bsmPrice": st.column_config.NumberColumn("BSM Price", format="$%.2f"),
                    "volume": st.column_config.NumberColumn("Volume"),
                    "openInterest": st.column_config.NumberColumn("Open Int"),
                    "impliedVolatility": st.column_config.TextColumn("Implied Vol"),
                    "delta": st.column_config.NumberColumn("Delta (Δ)", format="%.4f"),
                    "gamma": st.column_config.NumberColumn("Gamma (Γ)", format="%.5f"),
                    "vega": st.column_config.NumberColumn("Vega (1%)", format="$%.4f"),
                    "theta": st.column_config.NumberColumn("Theta (Daily)", format="$%.4f"),
                    "rho": st.column_config.NumberColumn("Rho (1%)", format="$%.4f"),
                    "inTheMoney": st.column_config.CheckboxColumn("ITM")
                },
                use_container_width=True,
                height=450
            )

        # --- SECTION 2: VOLATILITY SMILE CHART ---
        with tab2:
            st.subheader("Implied Volatility Smile & Skew Curve")
            calls_df = df[df["optionType"] == "call"].sort_values("strike")
            puts_df = df[df["optionType"] == "put"].sort_values("strike")

            fig_vol = go.Figure()

            fig_vol.add_trace(go.Scatter(
                x=calls_df["strike"],
                y=calls_df["impliedVolatility"] * 100,
                mode='lines+markers',
                name='Calls IV (%)',
                line=dict(color='#2563EB', width=2),
                marker=dict(size=6)
            ))

            fig_vol.add_trace(go.Scatter(
                x=puts_df["strike"],
                y=puts_df["impliedVolatility"] * 100,
                mode='lines+markers',
                name='Puts IV (%)',
                line=dict(color='#DC2626', width=2, dash='dash'),
                marker=dict(size=6)
            ))

            # Vertical line for Spot Price
            fig_vol.add_vline(
                x=spot_price,
                line_dash="dot",
                line_color="#10B981",
                annotation_text=f"Spot (${spot_price:.2f})",
                annotation_position="top left"
            )

            fig_vol.update_layout(
                title=f"Volatility Smile / Skew ({market_data['symbol']} - {market_data['expiration_date']})",
                xaxis_title="Strike Price ($K$)",
                yaxis_title="Implied Volatility (%)",
                hovermode="x unified",
                template="plotly_white",
                height=500
            )

            st.plotly_chart(fig_vol, use_container_width=True)

            # Volatility Skew Summary Card
            v_skew = res["vol_skew"]
            put_25d = f"{v_skew['put_25d_iv']*100:.2f}%" if v_skew.get('put_25d_iv') else "N/A"
            call_25d = f"{v_skew['call_25d_iv']*100:.2f}%" if v_skew.get('call_25d_iv') else "N/A"
            st.info(f"**Volatility Skew Pattern**: {v_skew.get('skew_pattern', 'N/A')} | **25Δ Put IV**: {put_25d} | **ATM IV**: {v_skew.get('atm_avg_iv', 0)*100:.2f}% | **25Δ Call IV**: {call_25d} | **25Δ Skew**: {v_skew.get('skew_vol_points', 0):+.2f} vol pts")

        # --- SECTION 3: STRESS-TEST VISUALIZATION ---
        with tab3:
            st.subheader("Interactive Stress-Test P&L Heatmap Matrix")
            col_st1, col_st2 = st.columns(2)
            with col_st1:
                available_strikes = sorted(df["strike"].unique())
                atm_strike = res["atm_info"].get("atm_strike", spot_price)
                closest_idx = int(np.argmin([abs(s - atm_strike) for s in available_strikes])) if available_strikes else 0
                st_strike = st.selectbox("Select Target Strike for Stress Test", options=available_strikes, index=closest_idx)
            with col_st2:
                st_type = st.radio("Select Target Option Type", ["call", "put"], horizontal=True)

            # Re-generate stress matrix if user changes strike/type
            target_row = df[(df["strike"] == st_strike) & (df["optionType"] == st_type.lower())]
            base_iv = float(target_row.iloc[0]["impliedVolatility"]) if not target_row.empty else res["vol_skew"].get("atm_avg_iv", 0.20)
            
            from agent_engine.tools import generate_stress_test_matrix
            st_matrix = generate_stress_test_matrix(
                spot_price=spot_price,
                strike=st_strike,
                option_type=st_type,
                T=market_data["T_years"],
                r=market_data["risk_free_rate"],
                base_iv=base_iv,
                q=market_data["dividend_yield"]
            )

            fig_heat = px.imshow(
                st_matrix["pnl_pct_matrix"],
                labels=dict(x="Spot Price Shock (%)", y="Volatility Shock (%)", color="P&L (%)"),
                x=st_matrix["spot_shocks"],
                y=st_matrix["vol_shocks"],
                text_auto=".1f",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0
            )

            fig_heat.update_layout(
                title=f"Option Return (%) Stress Matrix: ${st_strike:.2f} {st_type.upper()} (Base Option Price: ${st_matrix['base_price']:.2f})",
                xaxis_title="Spot Price Shock (%)",
                yaxis_title="Volatility Shock (%)",
                template="plotly_white",
                height=500
            )

            st.plotly_chart(fig_heat, use_container_width=True)

            # Downside & Upside Summary Cards
            col_sc1, col_sc2 = st.columns(2)
            downside = st_matrix.get("extreme_downside", {})
            upside = st_matrix.get("extreme_upside", {})
            col_sc1.error(f"**Extreme Downside (-20% Spot, +50% Vol)**: Stressed Price = **${downside.get('stressed_price', 0.0):.2f}** | P&L = **${downside.get('pnl_dollar', 0.0):+.2f}** (**{downside.get('pnl_pct', 0.0):+.1f}%**)")
            col_sc2.success(f"**Extreme Upside (+20% Spot, -50% Vol)**: Stressed Price = **${upside.get('stressed_price', 0.0):.2f}** | P&L = **${upside.get('pnl_dollar', 0.0):+.2f}** (**{upside.get('pnl_pct', 0.0):+.1f}%**)")

        # --- SECTION 4: AI REPORT PANEL ---
        with tab4:
            st.subheader("🤖 Agentic Quantitative Options Research Report")
            st.markdown(res["final_report"])

            st.markdown("---")
            with st.expander("🔍 View Data Agent & Quant Agent Sub-Reports"):
                col_r1, col_r2 = st.columns(2)
                with col_r1:
                    st.markdown("### Data Agent Output")
                    st.markdown(res["data_report"])
                with col_r2:
                    st.markdown("### Quant / Risk Agent Output")
                    st.markdown(res["quant_report"])
else:
    st.info("👈 Please enter a stock ticker in the sidebar and click **'🚀 Run Analysis & Agents'** to launch the pipeline.")
