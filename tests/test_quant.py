import unittest
import numpy as np
from quant_engine.black_scholes import bsm_price, bsm_greeks
from quant_engine.iv_solver import calculate_implied_volatility

class TestQuantEngine(unittest.TestCase):

    def test_bsm_call_pricing_benchmark(self):
        # Benchmark test case: S=100, K=100, T=1, r=0.05, sigma=0.20, q=0.0
        S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0
        call_price = bsm_price(S, K, T, r, sigma, 'call', q)
        # Known theoretical value approx 10.45058
        self.assertAlmostEqual(call_price, 10.45058, places=4)

    def test_bsm_put_pricing_benchmark(self):
        S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.0
        put_price = bsm_price(S, K, T, r, sigma, 'put', q)
        # Known theoretical value approx 5.57352
        self.assertAlmostEqual(put_price, 5.57352, places=4)

    def test_call_put_parity(self):
        S, K, T, r, sigma, q = 120.0, 110.0, 0.5, 0.04, 0.25, 0.015
        call = bsm_price(S, K, T, r, sigma, 'call', q)
        put = bsm_price(S, K, T, r, sigma, 'put', q)
        
        # Parity: C - P = S * e^(-qT) - K * e^(-rT)
        lhs = call - put
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        self.assertAlmostEqual(lhs, rhs, places=5)

    def test_greeks_bounds(self):
        S, K, T, r, sigma, q = 100.0, 100.0, 0.25, 0.05, 0.20, 0.0
        c_res = bsm_greeks(S, K, T, r, sigma, 'call', q)
        p_res = bsm_greeks(S, K, T, r, sigma, 'put', q)

        # Call Delta in [0, 1], Put Delta in [-1, 0]
        self.assertGreaterEqual(c_res.delta, 0.0)
        self.assertLessEqual(c_res.delta, 1.0)
        self.assertGreaterEqual(p_res.delta, -1.0)
        self.assertLessEqual(p_res.delta, 0.0)

        # Delta relationship: Call Delta - Put Delta = exp(-qT)
        self.assertAlmostEqual(c_res.delta - p_res.delta, np.exp(-q * T), places=5)

        # Gamma & Vega must be positive and equal for Calls and Puts
        self.assertGreater(c_res.gamma, 0.0)
        self.assertAlmostEqual(c_res.gamma, p_res.gamma, places=6)
        self.assertGreater(c_res.vega, 0.0)
        self.assertAlmostEqual(c_res.vega, p_res.vega, places=6)

    def test_iv_solver_convergence(self):
        S, K, T, r, target_iv, q = 150.0, 145.0, 0.75, 0.045, 0.28, 0.01
        market_price = bsm_price(S, K, T, r, target_iv, 'call', q)

        calc_iv = calculate_implied_volatility(market_price, S, K, T, r, 'call', q)
        self.assertIsNotNone(calc_iv)
        self.assertAlmostEqual(calc_iv, target_iv, places=4)

if __name__ == "__main__":
    unittest.main()
