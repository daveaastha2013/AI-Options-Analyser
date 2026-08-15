import numpy as np
from scipy.stats import norm
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class BlackScholesResult:
    price: float
    delta: float
    gamma: float
    vega: float          # Vega per 1.0 (100%) vol change
    vega_1pct: float     # Vega per 1% vol change
    theta: float         # Annual Theta
    theta_daily: float   # Daily Theta (Theta / 365)
    rho: float           # Rho per 1.0 (100%) interest rate change
    rho_1pct: float      # Rho per 1% interest rate change
    d1: float
    d2: float

def bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = 'call',
    q: float = 0.0
) -> float:
    """
    Computes European option price using Black-Scholes-Merton model with continuous dividend yield q.

    Parameters:
    - S: Spot price of underlying (> 0)
    - K: Strike price (> 0)
    - T: Time to expiration in years (>= 0)
    - r: Risk-free interest rate (decimal, e.g., 0.05 for 5%)
    - sigma: Volatility (decimal, e.g., 0.20 for 20%)
    - option_type: 'call' or 'put'
    - q: Continuous dividend yield (decimal, e.g., 0.02 for 2%)
    """
    option_type = option_type.lower()
    if T <= 0:
        if option_type == 'call':
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)

    if sigma <= 1e-8:
        discount_factor = np.exp(-r * T)
        forward_price = S * np.exp((r - q) * T)
        if option_type == 'call':
            return max((forward_price - K) * discount_factor, 0.0)
        else:
            return max((K - forward_price) * discount_factor, 0.0)

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError(f"Invalid option type: {option_type}. Must be 'call' or 'put'.")

    return float(price)

def bsm_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = 'call',
    q: float = 0.0
) -> BlackScholesResult:
    """
    Calculates analytical BSM Option Price and 5 Greeks (Delta, Gamma, Vega, Theta, Rho).
    """
    option_type = option_type.lower()

    if T <= 0 or sigma <= 1e-8:
        price = bsm_price(S, K, T, r, sigma, option_type, q)
        if option_type == 'call':
            delta = 1.0 if S > K else 0.0
        else:
            delta = -1.0 if K > S else 0.0
        return BlackScholesResult(
            price=price,
            delta=delta,
            gamma=0.0,
            vega=0.0,
            vega_1pct=0.0,
            theta=0.0,
            theta_daily=0.0,
            rho=0.0,
            rho_1pct=0.0,
            d1=0.0,
            d2=0.0
        )

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    n_d1 = norm.pdf(d1)
    N_d1 = norm.cdf(d1)
    N_d2 = norm.cdf(d2)
    N_minus_d1 = norm.cdf(-d1)
    N_minus_d2 = norm.cdf(-d2)

    exp_minus_qT = np.exp(-q * T)
    exp_minus_rT = np.exp(-r * T)

    # Option Price
    if option_type == 'call':
        price = S * exp_minus_qT * N_d1 - K * exp_minus_rT * N_d2
        delta = exp_minus_qT * N_d1
        theta = (- (S * exp_minus_qT * n_d1 * sigma) / (2 * sqrt_T)
                 - r * K * exp_minus_rT * N_d2
                 + q * S * exp_minus_qT * N_d1)
        rho = K * T * exp_minus_rT * N_d2
    elif option_type == 'put':
        price = K * exp_minus_rT * N_minus_d2 - S * exp_minus_qT * N_minus_d1
        delta = -exp_minus_qT * N_minus_d1
        theta = (- (S * exp_minus_qT * n_d1 * sigma) / (2 * sqrt_T)
                 + r * K * exp_minus_rT * N_minus_d2
                 - q * S * exp_minus_qT * N_minus_d1)
        rho = -K * T * exp_minus_rT * N_minus_d2
    else:
        raise ValueError(f"Invalid option type: {option_type}. Must be 'call' or 'put'.")

    # Gamma and Vega are identical for Calls and Puts
    gamma = (exp_minus_qT * n_d1) / (S * sigma * sqrt_T)
    vega = S * exp_minus_qT * n_d1 * sqrt_T
    vega_1pct = vega / 100.0
    theta_daily = theta / 365.0
    rho_1pct = rho / 100.0

    return BlackScholesResult(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        vega_1pct=float(vega_1pct),
        theta=float(theta),
        theta_daily=float(theta_daily),
        rho=float(rho),
        rho_1pct=float(rho_1pct),
        d1=float(d1),
        d2=float(d2)
    )
