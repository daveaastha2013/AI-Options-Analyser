import numpy as np
from .black_scholes import bsm_price, bsm_greeks
from typing import Optional

def calculate_implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = 'call',
    q: float = 0.0,
    max_iterations: int = 100,
    precision: float = 1e-5
) -> float:
    """
    Computes Implied Volatility (IV) given market option price.
    Uses Newton-Raphson method with analytical Vega derivative.
    Falls back to Bisection search if Newton-Raphson fails or encounters zero Vega.

    Returns float IV (decimal) or np.nan if unsolveable.
    """
    if market_price is None or np.isnan(market_price) or market_price <= 0:
        return np.nan

    if T <= 0 or S <= 0 or K <= 0:
        return np.nan

    option_type = option_type.lower()
    exp_minus_rT = np.exp(-r * T)
    exp_minus_qT = np.exp(-q * T)

    # Intrinsic value bounds check
    if option_type == 'call':
        intrinsic = max(S * exp_minus_qT - K * exp_minus_rT, 0.0)
        max_possible = S * exp_minus_qT
    else:
        intrinsic = max(K * exp_minus_rT - S * exp_minus_qT, 0.0)
        max_possible = K * exp_minus_rT

    if market_price < intrinsic - 1e-4 or market_price > max_possible + 1e-4:
        return np.nan

    # 1. Newton-Raphson Method
    # Initial guess using Brenner-Subrahmanyam approximation or 0.20
    try:
        sigma = np.sqrt(2 * np.pi / T) * (market_price / S)
        if sigma <= 0.001 or sigma > 5.0 or np.isnan(sigma):
            sigma = 0.25
    except Exception:
        sigma = 0.25

    for i in range(max_iterations):
        result = bsm_greeks(S, K, T, r, sigma, option_type, q)
        diff = result.price - market_price

        if abs(diff) < precision:
            return float(sigma)

        vega = result.vega
        if vega < 1e-8:
            break  # Vega too small for Newton-Raphson step, trigger bisection fallback

        sigma = sigma - diff / vega
        if sigma <= 1e-4 or sigma > 5.0:
            break  # Stepped outside reasonable bounds

    # 2. Bisection Fallback Method
    low_sigma = 1e-4
    high_sigma = 5.0

    p_low = bsm_price(S, K, T, r, low_sigma, option_type, q)
    p_high = bsm_price(S, K, T, r, high_sigma, option_type, q)

    if (p_low - market_price) * (p_high - market_price) > 0:
        # Market price outside [p_low, p_high]
        return np.nan

    for _ in range(max_iterations):
        mid_sigma = 0.5 * (low_sigma + high_sigma)
        p_mid = bsm_price(S, K, T, r, mid_sigma, option_type, q)
        diff = p_mid - market_price

        if abs(diff) < precision or (high_sigma - low_sigma) < 1e-6:
            return float(mid_sigma)

        if (p_low - market_price) * (diff) <= 0:
            high_sigma = mid_sigma
            p_high = p_mid
        else:
            low_sigma = mid_sigma
            p_low = p_mid

    return float(0.5 * (low_sigma + high_sigma))
