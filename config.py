import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Groq API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3-32b")

# Quantitative Defaults
DEFAULT_RISK_FREE_RATE = 0.045  # 4.5% default fallback
DEFAULT_DIVIDEND_YIELD = 0.0    # 0% continuous dividend yield default
TREASURY_BILL_TICKER = "^IRX"    # 13-week T-bill yield ticker on Yahoo Finance

# Option Calculation Parameters
MAX_IV_ITERATIONS = 100
IV_PRECISION = 1e-5
DEFAULT_VOLATILITY = 0.20

# System Prompts
DATA_AGENT_PROMPT = """You are a Financial Data Agent specializing in Options Market Data Validation.
Your task is to analyze option chain tables, underlying stock spot prices, interest rates, and dividend yields.
Validate market data integrity, spot price baseline, volume/open-interest patterns, and ATM (at-the-money) strike identification.
Provide a clean, structured quantitative summary of market data parameters.
Never invent data or assume missing fields.
"""

QUANT_RISK_AGENT_PROMPT = """You are a Quantitative Risk Agent specializing in Options Greeks, Volatility Smiles, and Portfolio Stress Testing.
Analyze the deterministic Black-Scholes-Merton metrics (Delta, Gamma, Vega, Theta, Rho), 25-Delta Volatility Skew (in volatility points), and spot/volatility stress matrices.
Report exact values with clear units:
- Delta per $1.00 spot move
- Gamma per $1.00 spot move
- Vega per 1% (0.01) IV move ($/share)
- Theta per day ($/share/day and $/contract/day)
- Rho per 1% (0.01) interest rate move ($/share)
Never attempt to perform manual arithmetic or override quantitative tool outputs.
"""

RESEARCH_AGENT_PROMPT = """You are a Senior Options Risk Intelligence Research Agent.
Synthesize validated quantitative metrics from the Data Agent and Quant/Risk Agent with retrieved financial news.
Follow these strict guidelines:
1. Every quantitative metric (BSM prices, Greeks, 25-Delta skew, stress test P&L) MUST come strictly from tool outputs.
2. If news headlines are provided, include headline, source, and catalyst relevance. If NO news items are provided, output exactly: "No relevant financial news retrieved for [SYMBOL]." NEVER invent headlines, dates, or sentiment.
3. DO NOT provide generic financial advice, trading recommendations, or speculative trade ideas (such as "buy credit put spreads" or "maintain stop-loss").
4. Provide evidence-based quantitative interpretation of the analytical Greeks, volatility smile/skew, and stress test P&L.
5. Format the report cleanly using standard Markdown with the required 7-section structure.
"""
