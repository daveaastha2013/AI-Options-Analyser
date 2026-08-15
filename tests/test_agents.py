import unittest
import pandas as pd
import numpy as np
from agent_engine.tools import (
    compute_atm_options,
    compute_volatility_smile_summary,
    compute_greeks_summary,
    generate_stress_test_matrix
)
from agent_engine.agents import DataAgent, QuantRiskAgent, ResearchAgent

class TestAgentEngine(unittest.TestCase):

    def setUp(self):
        # Sample options dataframe for testing tools
        self.sample_df = pd.DataFrame([
            {"strike": 90.0, "optionType": "put", "impliedVolatility": 0.25, "delta": -0.20, "gamma": 0.015, "vega": 0.08, "theta": -0.02, "rho": -0.01},
            {"strike": 100.0, "optionType": "call", "impliedVolatility": 0.20, "delta": 0.52, "gamma": 0.025, "vega": 0.12, "theta": -0.04, "rho": 0.03},
            {"strike": 100.0, "optionType": "put", "impliedVolatility": 0.20, "delta": -0.48, "gamma": 0.025, "vega": 0.12, "theta": -0.03, "rho": -0.02},
            {"strike": 110.0, "optionType": "call", "impliedVolatility": 0.18, "delta": 0.22, "gamma": 0.018, "vega": 0.09, "theta": -0.025, "rho": 0.015}
        ])

    def test_compute_atm_options(self):
        atm = compute_atm_options(self.sample_df, spot_price=100.0)
        self.assertEqual(atm.get("atm_strike"), 100.0)
        self.assertIn("atm_call", atm)
        self.assertIn("atm_put", atm)

    def test_compute_volatility_smile_summary(self):
        v_skew = compute_volatility_smile_summary(self.sample_df, spot_price=100.0)
        self.assertIn("skew_pattern", v_skew)
        self.assertIn("skew_vol_points", v_skew)

    def test_generate_stress_test_matrix(self):
        matrix = generate_stress_test_matrix(
            spot_price=100.0,
            strike=100.0,
            option_type="call",
            T=1.0,
            r=0.05,
            base_iv=0.20
        )
        self.assertEqual(len(matrix["spot_shocks"]), 5)
        self.assertEqual(len(matrix["vol_shocks"]), 5)
        self.assertEqual(len(matrix["pnl_pct_matrix"]), 5)
        self.assertEqual(len(matrix["pnl_pct_matrix"][0]), 5)

    def test_offline_agents(self):
        data_agent = DataAgent(api_key="")
        quant_agent = QuantRiskAgent(api_key="")
        research_agent = ResearchAgent(api_key="")

        m_data = {
            "symbol": "AAPL",
            "company_name": "Apple Inc.",
            "spot_price": 180.0,
            "risk_free_rate": 0.045,
            "dividend_yield": 0.005,
            "expiration_date": "2026-09-18",
            "days_to_expiration": 30,
            "T_years": 30/365.0,
            "options_df": self.sample_df
        }
        atm_info = compute_atm_options(self.sample_df, 180.0)

        d_report = data_agent.run(m_data, atm_info)
        self.assertIn("Underlying Spot Price", d_report)

        v_skew = compute_volatility_smile_summary(self.sample_df, 180.0)
        g_sum = compute_greeks_summary(self.sample_df, spot_price=180.0)
        st_mat = generate_stress_test_matrix(180.0, 180.0, "call", 0.1, 0.045, 0.20)

        q_report = quant_agent.run("AAPL", v_skew, g_sum, st_mat)
        self.assertIn("Volatility Skew", q_report)

        r_report = research_agent.run("AAPL", d_report, q_report, [])
        self.assertIn("Quantitative Options Research Report", r_report)

if __name__ == "__main__":
    unittest.main()
