import os
import json
from typing import Dict, Any, List, Optional
from groq import Groq
from config import (
    DEFAULT_GROQ_MODEL,
    DATA_AGENT_PROMPT,
    QUANT_RISK_AGENT_PROMPT,
    RESEARCH_AGENT_PROMPT
)

def get_groq_client(api_key: Optional[str] = None) -> Optional[Groq]:
    key = api_key or os.getenv("GROQ_API_KEY", "")
    if not key or key.strip() == "" or key.startswith("your_"):
        return None
    try:
        return Groq(api_key=key.strip())
    except Exception as e:
        print(f"[Warning] Groq client init failed: {e}")
        return None

class DataAgent:
    """
    Data Agent: Validates market data, option chain integrity, and baseline parameters.
    """
    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_GROQ_MODEL):
        self.client = get_groq_client(api_key)
        self.model = model

    def run(self, market_data: Dict[str, Any], atm_info: Dict[str, Any]) -> str:
        symbol = market_data.get("symbol", "N/A")
        spot = market_data.get("spot_price", 0.0)
        r = market_data.get("risk_free_rate", 0.0)
        q = market_data.get("dividend_yield", 0.0)
        exp = market_data.get("expiration_date", "N/A")
        days = market_data.get("days_to_expiration", 0)
        T_years = market_data.get("T_years", 0.0)
        df = market_data.get("options_df", pd.DataFrame() if 'pd' in locals() else [])

        context = f"""
        Stock Symbol: {symbol} ({market_data.get('company_name', '')})
        Spot Price ($S$): ${spot:.2f}
        Risk-Free Rate ($r$): {r*100:.2f}% (13-week T-Bill yield ^IRX)
        Continuous Dividend Yield ($q$): {q*100:.4f}%
        Option Expiration Date: {exp} ({days} days to expiration, T = {T_years:.4f} years)
        ATM Strike: ${atm_info.get('atm_strike', spot):.2f}
        ATM Call Mid Price: ${atm_info.get('atm_call', {}).get('mid', 0.0):.2f} (IV: {atm_info.get('atm_call', {}).get('impliedVolatility', 0.0)*100:.2f}%)
        ATM Put Mid Price: ${atm_info.get('atm_put', {}).get('mid', 0.0):.2f} (IV: {atm_info.get('atm_put', {}).get('impliedVolatility', 0.0)*100:.2f}%)
        Analyzed Option Contracts: {len(df)}
        """

        if self.client is None:
            return f"""- **Underlying Spot Price**: ${spot:.2f} ({symbol})
- **Expiry Contract**: {exp} ({days} days to expiration, T = {T_years:.4f} years)
- **ATM Strike**: ${atm_info.get('atm_strike', spot):.2f}
- **Risk-Free Rate ($r$)**: {r*100:.2f}%
- **Continuous Dividend Yield ($q$)**: {q*100:.4f}%
- **Option Contracts Analyzed**: {len(df)} contracts validated"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": DATA_AGENT_PROMPT},
                    {"role": "user", "content": f"Validate and summarize market data:\n{context}"}
                ],
                temperature=0.2,
                max_tokens=600
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"- Spot: ${spot:.2f} | Expiry: {exp} ({days}d) | r: {r*100:.2f}% | q: {q*100:.4f}%"

class QuantRiskAgent:
    """
    Quant/Risk Agent: Analyzes analytical BSM Greeks, 25-Delta Volatility Skew, and Stress Matrices.
    """
    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_GROQ_MODEL):
        self.client = get_groq_client(api_key)
        self.model = model

    def run(
        self,
        symbol: str,
        vol_skew: Dict[str, Any],
        greeks_summary: Dict[str, Any],
        stress_matrix: Dict[str, Any]
    ) -> str:
        downside = stress_matrix.get("extreme_downside", {})
        upside = stress_matrix.get("extreme_upside", {})
        base_p = stress_matrix.get("base_price", 0.0)
        target_strike = stress_matrix.get("strike", 0.0)
        opt_type = stress_matrix.get("option_type", "CALL")

        context = f"""
        Ticker: {symbol}
        ATM Implied Volatility: {vol_skew.get('atm_avg_iv', 0.0)*100:.2f}%
        25Δ Put IV: {vol_skew.get('put_25d_iv')*100 if vol_skew.get('put_25d_iv') else 'N/A'}%
        25Δ Call IV: {vol_skew.get('call_25d_iv')*100 if vol_skew.get('call_25d_iv') else 'N/A'}%
        25Δ Put-Call Skew Spread: {vol_skew.get('skew_vol_points', 0.0):+.2f} volatility points
        Skew Summary: {vol_skew.get('skew_pattern', 'N/A')}
        
        ATM Strike: ${greeks_summary.get('atm_strike', 0.0):.2f}
        ATM Call Delta (Δ): {greeks_summary.get('atm_call_delta', 0.0):.4f} (per $1.00 spot price change)
        ATM Put Delta (Δ): {greeks_summary.get('atm_put_delta', 0.0):.4f} (per $1.00 spot price change)
        ATM Gamma (Γ): {greeks_summary.get('atm_gamma', 0.0):.5f} (change in Delta per $1.00 spot move)
        ATM Vega (1% IV): ${greeks_summary.get('atm_vega_1pct', 0.0):.4f}/share (${greeks_summary.get('atm_vega_contract', 0.0):.2f}/contract per 1% IV move)
        ATM Daily Theta (Θ): ${greeks_summary.get('atm_theta_daily', 0.0):.4f}/share/day (${greeks_summary.get('atm_theta_contract', 0.0):.2f}/contract/day)
        ATM Rho (1% r): ${greeks_summary.get('atm_rho_1pct', 0.0):.4f}/share (per 1% interest rate move)
        Max Gamma Strike: ${greeks_summary.get('max_gamma_strike', 0.0):.2f} (Gamma = {greeks_summary.get('max_gamma_val', 0.0):.5f})
        Gamma Profile: {greeks_summary.get('gamma_description', '')}

        Stress Test Target Contract: ${target_strike:.2f} {opt_type} (Base Option Price: ${base_p:.2f})
        Extreme Downside Stress (-20% Spot, +50% Vol): Stressed Price = ${downside.get('stressed_price', 0.0):.2f} | P&L = ${downside.get('pnl_dollar', 0.0):+.2f} ({downside.get('pnl_pct', 0.0):+.1f}%)
        Extreme Upside Stress (+20% Spot, -50% Vol): Stressed Price = ${upside.get('stressed_price', 0.0):.2f} | P&L = ${upside.get('pnl_dollar', 0.0):+.2f} ({upside.get('pnl_pct', 0.0):+.1f}%)
        """

        if self.client is None:
            return f"""- **Volatility Skew**: {vol_skew.get('skew_pattern')} (25Δ Skew: {vol_skew.get('skew_vol_points', 0.0):+.2f} vol pts)
- **ATM Greeks Sensitivity**:
  - Delta ($\Delta$): Call {greeks_summary.get('atm_call_delta', 0.0):.4f} / Put {greeks_summary.get('atm_put_delta', 0.0):.4f} (per $1.00 spot move)
  - Gamma ($\Gamma$): {greeks_summary.get('atm_gamma', 0.0):.5f} (Delta change per $1.00 spot move)
  - Vega (1% IV): ${greeks_summary.get('atm_vega_1pct', 0.0):.4f}/share (${greeks_summary.get('atm_vega_contract', 0.0):.2f}/contract per 1% IV move)
  - Daily Theta ($\Theta$): ${greeks_summary.get('atm_theta_daily', 0.0):.4f}/share/day (${greeks_summary.get('atm_theta_contract', 0.0):.2f}/contract/day)
  - Rho (1% $r$): ${greeks_summary.get('atm_rho_1pct', 0.0):.4f}/share per 1% rate move
- **Stress-Test P&L Matrix** (${target_strike:.2f} {opt_type}, Base Price = ${base_p:.2f}):
  - Extreme Downside (-20% Spot, +50% Vol): Price ${downside.get('stressed_price', 0.0):.2f} | P&L ${downside.get('pnl_dollar', 0.0):+.2f} ({downside.get('pnl_pct', 0.0):+.1f}%)
  - Extreme Upside (+20% Spot, -50% Vol): Price ${upside.get('stressed_price', 0.0):.2f} | P&L ${upside.get('pnl_dollar', 0.0):+.2f} ({upside.get('pnl_pct', 0.0):+.1f}%)"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": QUANT_RISK_AGENT_PROMPT},
                    {"role": "user", "content": f"Summarize quantitative option risks and Greeks:\n{context}"}
                ],
                temperature=0.2,
                max_tokens=900
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"- Vol Skew: {vol_skew.get('skew_pattern')} | Downside P&L: {downside.get('pnl_pct', 0.0):+.1f}%"

class ResearchAgent:
    """
    Research Agent: Synthesizes Data Agent output, Quant Agent output, and news catalysts into a polished 7-section report.
    """
    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_GROQ_MODEL):
        self.client = get_groq_client(api_key)
        self.model = model

    def run(
        self,
        symbol: str,
        data_report: str,
        quant_report: str,
        news_items: List[Dict[str, Any]]
    ) -> str:
        if news_items:
            news_lines = []
            for item in news_items[:5]:
                sentiment = item.get('sentiment', 'Neutral')
                title = item.get('title', '')
                pub = item.get('publisher', 'Yahoo Finance')
                date_str = item.get('published', 'Recent')
                news_lines.append(f"- **[{sentiment}]** {title} (*{pub}*, {date_str})")
            news_summary = "\n".join(news_lines)
        else:
            news_summary = f"No relevant financial news retrieved for {symbol}."

        context = f"""
        Stock Ticker: {symbol}
        
        === DATA AGENT FINDINGS ===
        {data_report}
        
        === QUANT / RISK AGENT FINDINGS ===
        {quant_report}
        
        === RECENT FINANCIAL NEWS ===
        {news_summary}
        """

        if self.client is None:
            return f"""# Quantitative Options Research Report: {symbol}

## 1. Market Snapshot
{data_report}

## 2. Options & Volatility
- **Volatility Breakdown**:
  {quant_report.split('- **ATM Greeks')[0].strip() if '- **ATM Greeks' in quant_report else quant_report}

## 3. Greeks & Risk
{quant_report}

## 4. Stress Analysis
- **Stress Matrix Context**: Evaluated across Spot Shocks [-20% to +20%] and Volatility Shocks [-50% to +50%].
{quant_report.split('- **Stress-Test P&L Matrix**')[-1].strip() if '- **Stress-Test P&L Matrix**' in quant_report else ''}

## 5. Financial News
{news_summary}

## 6. Quantitative Interpretation
- **Pricing & Skew**: The continuous Black-Scholes-Merton pricing incorporates current risk-free interest rates and dividend yield assumptions. 25-Delta volatility skew reflects asymmetric market pricing across call and put contracts.
- **Sensitivity Parameters**: Option exposure is governed by local Gamma curvature and Vega sensitivity. Time decay ($\Theta$) imposes a daily cost of holding long option positions.
- **Stress Dynamics**: Nonlinear P&L performance during extreme market moves demonstrates the impact of simultaneous spot price shocks and volatility regime shifts.

## 7. Risk Considerations
- **Model Parameters**: BSM assumptions rely on log-normal asset returns and continuous hedging. Realized market volatility may jump during earnings or macro announcements.
- **Greeks Pinning**: Near expiration, high Gamma accentuates delta changes, requiring careful risk oversight around ATM strikes.
- **Liquidity & Spread Risk**: Wider bid-ask spreads during market stress can impact execution pricing.
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RESEARCH_AGENT_PROMPT},
                    {"role": "user", "content": f"Generate the polished 7-section Quantitative Options Research Report:\n{context}"}
                ],
                temperature=0.2,
                max_tokens=2200
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"""# Quantitative Options Research Report: {symbol}

## 1. Market Snapshot
{data_report}

## 2. Options & Volatility
{quant_report}

## 3. Financial News
{news_summary}

## 4. Quantitative Interpretation
Analysis performed for {symbol}. (API Notice: {e})
"""

