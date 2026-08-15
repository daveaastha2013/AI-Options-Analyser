from typing import Dict, Any, Optional
from data_engine.yfinance_client import fetch_option_chain_data, fetch_risk_free_rate, fetch_stock_quote
from data_engine.news_client import fetch_ticker_news
from agent_engine.tools import (
    compute_atm_options,
    compute_volatility_smile_summary,
    compute_greeks_summary,
    generate_stress_test_matrix
)
from agent_engine.agents import DataAgent, QuantRiskAgent, ResearchAgent
from config import DEFAULT_GROQ_MODEL

def run_agentic_pipeline(
    ticker_symbol: str,
    expiration_date: str,
    r_override: Optional[float] = None,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GROQ_MODEL,
    selected_strike: Optional[float] = None,
    selected_option_type: str = "call"
) -> Dict[str, Any]:
    """
    Executes the complete 3-Agent pipeline sequentially:
    Data Agent -> Quant/Risk Agent -> Research Agent
    """
    # 1. Fetch Market Data & Options Chain
    market_data = fetch_option_chain_data(
        ticker_symbol=ticker_symbol,
        expiration_date=expiration_date,
        r=r_override
    )
    df = market_data["options_df"]
    spot_price = market_data["spot_price"]

    # 2. Fetch News & Sentiment
    news_items = fetch_ticker_news(ticker_symbol)

    # 3. Calculate Quantitative Tool Metrics
    atm_info = compute_atm_options(df, spot_price)
    vol_skew = compute_volatility_smile_summary(df, spot_price)
    greeks_sum = compute_greeks_summary(df, spot_price)

    # Determine option contract for stress testing
    if selected_strike is None or selected_strike <= 0:
        selected_strike = atm_info.get("atm_strike", spot_price)

    # Find matching option row or calculate defaults
    target_row = df[(df["strike"] == selected_strike) & (df["optionType"] == selected_option_type.lower())]
    if not target_row.empty:
        base_iv = float(target_row.iloc[0]["impliedVolatility"])
    else:
        base_iv = vol_skew.get("atm_avg_iv", 0.20)
        if base_iv <= 0:
            base_iv = 0.20

    T_years = market_data["T_years"]
    r_rate = market_data["risk_free_rate"]
    q_rate = market_data["dividend_yield"]

    stress_matrix = generate_stress_test_matrix(
        spot_price=spot_price,
        strike=selected_strike,
        option_type=selected_option_type,
        T=T_years,
        r=r_rate,
        base_iv=base_iv,
        q=q_rate
    )

    # 4. Instantiate & Run 3 AI Agents
    data_agent = DataAgent(api_key=api_key, model=model_name)
    quant_agent = QuantRiskAgent(api_key=api_key, model=model_name)
    research_agent = ResearchAgent(api_key=api_key, model=model_name)

    data_report = data_agent.run(market_data, atm_info)
    quant_report = quant_agent.run(ticker_symbol, vol_skew, greeks_sum, stress_matrix)
    final_report = research_agent.run(ticker_symbol, data_report, quant_report, news_items)

    return {
        "market_data": market_data,
        "options_df": df,
        "news_items": news_items,
        "atm_info": atm_info,
        "vol_skew": vol_skew,
        "greeks_summary": greeks_sum,
        "stress_matrix": stress_matrix,
        "selected_strike": selected_strike,
        "selected_option_type": selected_option_type,
        "data_report": data_report,
        "quant_report": quant_report,
        "final_report": final_report
    }
