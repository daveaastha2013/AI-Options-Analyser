# 📈 Agentic Quantitative Options Research & Risk Engine

A high-performance quantitative financial analysis platform and multi-agent LLM intelligence system for European options pricing, volatility surface modeling, analytical Greeks computation, stress testing, and automated market research.

---

## 🌟 Key Features

- **🧮 Quantitative BSM Options Engine**:
  - European Option Pricing with continuous dividend yield ($q$) support.
  - High-precision Implied Volatility (IV) solver combining **Newton-Raphson** (using analytical Vega derivative) with a robust **Bisection search fallback**.
  - Exact analytical computation of the **5 core Option Greeks**: Delta ($\Delta$), Gamma ($\Gamma$), Vega ($\Delta IV$), Theta ($\Theta$, daily and annual), and Rho ($\Delta r$).

- **📉 Volatility Smile & 25-Delta Skew Analysis**:
  - Identifies At-The-Money (ATM) strikes and computes 25-Delta Put/Call IV spreads.
  - Classifies skew dynamics (Downside Skew, Upside Skew, Flat Volatility).

- **🔥 Interactive Stress-Test Heatmap Matrix**:
  - Evaluates P&L ($\$$ and $\%$) across a 5x5 grid of Spot Price Shocks $[-20\%, -10\%, 0\%, +10\%, +20\%]$ and Volatility Shocks $[-50\%, -25\%, 0\%, +25\%, +50\%]$.

- **🤖 3-Agent Groq LLM Intelligence Pipeline**:
  - **Data Agent**: Validates market data integrity, spot price baseline, and option chain parameters.
  - **Quant & Risk Agent**: Analyzes analytical Greeks, volatility skew, and stress P&L matrices without manual arithmetic overrides.
  - **Research Agent**: Synthesizes validated quantitative outputs and live market news into a structured 7-section Quantitative Options Research Report.

- **🌐 Live Financial Market Integration**:
  - Real-time stock quotes, option chains, and continuous dividend yield calculations via `yfinance`.
  - Dynamic interest rate fetching using the 13-Week Treasury Bill yield (`^IRX`).
  - Integrated financial news scraping with rule-based sentiment tagging.

- **💻 Interactive Streamlit Dashboard**:
  - Tabbed interface featuring interactive dataframes, Plotly volatility smile curves, Plotly stress matrix heatmaps, and expandable sub-agent reports.

---

## 🏗️ System Architecture

```
quant agent/
├── app.py                       # Main Streamlit dashboard application
├── config.py                    # Global configuration, model defaults & system prompts
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variables template
├── README.md                    # Project documentation
├── quant_engine/                # Deterministic Quantitative Pricing Layer
│   ├── __init__.py
│   ├── black_scholes.py         # BSM pricing model & analytical 5 Greeks formulas
│   └── iv_solver.py             # Newton-Raphson & Bisection IV solver
├── data_engine/                 # Market Data & News Retrieval Layer
│   ├── __init__.py
│   ├── yfinance_client.py       # Stock quotes, option chains, T-Bill yield & yield validation
│   └── news_client.py           # Financial news retrieval & rule-based sentiment classifier
├── agent_engine/                # Multi-Agent LLM Orchestration & Tools
│   ├── __init__.py
│   ├── tools.py                 # Quantitative metrics tools (ATM identification, skew, Greeks, stress matrix)
│   ├── agents.py                # DataAgent, QuantRiskAgent, ResearchAgent classes (Groq LLM)
│   └── orchestrator.py          # Sequential pipeline orchestrator
└── tests/                       # Automated Test Suite
    ├── __init__.py
    ├── test_quant.py            # Unit tests for BSM pricing, Greeks, Call-Put Parity, IV convergence
    └── test_agents.py           # Unit tests for quantitative tools & offline fallback agents
```

---

## 📐 Mathematical Formulation

### 1. Black-Scholes-Merton (BSM) Option Model
$$d_1 = \frac{\ln(S / K) + \left(r - q + \frac{1}{2}\sigma^2\right)T}{\sigma \sqrt{T}}$$
$$d_2 = d_1 - \sigma \sqrt{T}$$

- **Call Price ($C$)**:
  $$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$
- **Put Price ($P$)**:
  $$P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

### 2. Analytical Option Greeks

| Greek | Definition & Formula | Unit / Interpretation |
| :--- | :--- | :--- |
| **Delta ($\Delta$)** | Call: $e^{-qT} N(d_1)$ \| Put: $-e^{-qT} N(-d_1)$ | Per $\$1.00$ spot price change |
| **Gamma ($\Gamma$)** | $\frac{e^{-qT} N'(d_1)}{S \sigma \sqrt{T}}$ | Change in Delta per $\$1.00$ spot move |
| **Vega** | $S e^{-qT} N'(d_1) \sqrt{T}$ | Scaled per $1\%$ ($0.01$) IV move ($\$/\text{share}$) |
| **Theta ($\Theta$)** | Time decay derivative divided by $365$ | Daily decay ($\$/\text{share}/\text{day}$) |
| **Rho ($\rho$)** | Interest rate derivative scaled by $0.01$ | $\$ \text{change}$ per $1\%$ rate move |

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9+
- Groq API Key (Sign up at [Groq Console](https://console.groq.com/))

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/quant-agent.git
cd "quant agent"
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Configuration
Create a `.env` file in the root directory (or copy `.env.example`):
```bash
cp .env.example .env
```
Update `.env` with your Groq API credentials:
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3-32b
```

---

## 🚀 Running the Application

### Launch Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Unit Tests

Run the full test suite using `unittest` or `pytest`:

```bash
# Using unittest
python -m unittest discover tests

# Using pytest
pytest
```

---

## 📄 License

This project is open-source under the MIT License.
