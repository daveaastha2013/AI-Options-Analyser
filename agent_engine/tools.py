import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from quant_engine.black_scholes import bsm_price, bsm_greeks

def compute_atm_options(df: pd.DataFrame, spot_price: float) -> Dict[str, Any]:
    """
    Identifies At-The-Money (ATM) call and put options closest to the spot price.
    """
    if df.empty:
        return {}

    df_copy = df.copy()
    df_copy["strike_diff"] = abs(df_copy["strike"] - spot_price)
    
    atm_calls = df_copy[df_copy["optionType"] == "call"].sort_values("strike_diff")
    atm_puts = df_copy[df_copy["optionType"] == "put"].sort_values("strike_diff")

    atm_call = atm_calls.iloc[0].to_dict() if not atm_calls.empty else {}
    atm_put = atm_puts.iloc[0].to_dict() if not atm_puts.empty else {}

    atm_strike = atm_call.get("strike") or atm_put.get("strike") or spot_price

    return {
        "atm_strike": float(atm_strike),
        "atm_call": atm_call,
        "atm_put": atm_put
    }

def compute_volatility_smile_summary(df: pd.DataFrame, spot_price: float) -> Dict[str, Any]:
    """
    Analyzes 25-Delta Put IV, ATM IV, 25-Delta Call IV, and 25-Delta Put-Call Skew in volatility points.
    If 25-delta contracts are not explicitly present, safely reports insufficient data instead of arbitrary claims.
    """
    if df.empty:
        return {
            "atm_avg_iv": 0.0,
            "put_25d_iv": None,
            "call_25d_iv": None,
            "skew_vol_points": 0.0,
            "skew_pattern": "Insufficient option chain data",
            "has_25d_skew": False
        }

    calls = df[df["optionType"] == "call"].copy()
    puts = df[df["optionType"] == "put"].copy()

    # ATM IV (options with strike closest to spot)
    atm_info = compute_atm_options(df, spot_price)
    atm_strike = atm_info.get("atm_strike", spot_price)
    atm_rows = df[df["strike"] == atm_strike]
    atm_avg_iv = float(atm_rows["impliedVolatility"].mean()) if not atm_rows.empty else float(df["impliedVolatility"].mean())

    # Find 25-Delta Call (Delta closest to 0.25)
    call_25d_iv = None
    if not calls.empty and "delta" in calls.columns:
        calls["delta_diff"] = abs(calls["delta"] - 0.25)
        closest_call = calls.sort_values("delta_diff").iloc[0]
        if closest_call["delta_diff"] < 0.15:  # Within reasonable delta range (0.10 to 0.40)
            call_25d_iv = float(closest_call["impliedVolatility"])

    # Find 25-Delta Put (Delta closest to -0.25)
    put_25d_iv = None
    if not puts.empty and "delta" in puts.columns:
        puts["delta_diff"] = abs(puts["delta"] - (-0.25))
        closest_put = puts.sort_values("delta_diff").iloc[0]
        if closest_put["delta_diff"] < 0.15:  # Within reasonable delta range (-0.40 to -0.10)
            put_25d_iv = float(closest_put["impliedVolatility"])

    if put_25d_iv is not None and call_25d_iv is not None:
        skew_vol_points = round((put_25d_iv - call_25d_iv) * 100.0, 2)
        has_25d_skew = True
        if skew_vol_points > 1.0:
            skew_pattern = f"25Δ Put IV is {skew_vol_points:+.2f} vol pts above 25Δ Call IV (Downside Skew)"
        elif skew_vol_points < -1.0:
            skew_pattern = f"25Δ Call IV is {abs(skew_vol_points):.2f} vol pts above 25Δ Put IV (Upside Skew)"
        else:
            skew_pattern = f"Flat Volatility Skew (25Δ Put-Call Spread: {skew_vol_points:+.2f} vol pts)"
    else:
        # Fallback to OTM Put vs OTM Call average IV
        otm_puts = puts[puts["strike"] < 0.95 * spot_price]
        otm_calls = calls[calls["strike"] > 1.05 * spot_price]
        avg_put_iv = float(otm_puts["impliedVolatility"].mean()) if not otm_puts.empty else atm_avg_iv
        avg_call_iv = float(otm_calls["impliedVolatility"].mean()) if not otm_calls.empty else atm_avg_iv
        skew_vol_points = round((avg_put_iv - avg_call_iv) * 100.0, 2)
        has_25d_skew = False
        skew_pattern = f"OTM Put IV vs Call IV Spread: {skew_vol_points:+.2f} vol pts (Approximate)"

    return {
        "atm_avg_iv": round(atm_avg_iv, 4),
        "put_25d_iv": round(put_25d_iv, 4) if put_25d_iv is not None else None,
        "call_25d_iv": round(call_25d_iv, 4) if call_25d_iv is not None else None,
        "skew_vol_points": skew_vol_points,
        "skew_pattern": skew_pattern,
        "has_25d_skew": has_25d_skew
    }

def compute_greeks_summary(df: pd.DataFrame, spot_price: float = 0.0) -> Dict[str, Any]:
    """
    Summarizes key Greeks across the option chain with clear units.
    Reports ATM Greeks (per-share and per 100-share contract level) as well as peak Gamma.
    """
    if df.empty:
        return {}

    calls = df[df["optionType"] == "call"]
    puts = df[df["optionType"] == "put"]

    # Peak Gamma Strike
    max_gamma_row = df.loc[df["gamma"].idxmax()] if not df.empty and df["gamma"].max() > 0 else None
    max_gamma_strike = float(max_gamma_row["strike"]) if max_gamma_row is not None else 0.0
    max_gamma_val = float(max_gamma_row["gamma"]) if max_gamma_row is not None else 0.0

    # ATM Strike Greeks
    if spot_price > 0:
        atm_strike = float(df.iloc[(df["strike"] - spot_price).abs().argsort()[:1]]["strike"].values[0])
    else:
        atm_strike = max_gamma_strike

    atm_calls = calls[calls["strike"] == atm_strike]
    atm_puts = puts[puts["strike"] == atm_strike]

    atm_call_row = atm_calls.iloc[0] if not atm_calls.empty else None
    atm_put_row = atm_puts.iloc[0] if not atm_puts.empty else None

    atm_call_delta = float(atm_call_row["delta"]) if atm_call_row is not None else 0.50
    atm_put_delta = float(atm_put_row["delta"]) if atm_put_row is not None else -0.50
    atm_gamma = float(atm_call_row["gamma"]) if atm_call_row is not None else (float(atm_put_row["gamma"]) if atm_put_row is not None else max_gamma_val)
    atm_vega_1pct = float(atm_call_row["vega"]) if atm_call_row is not None else 0.0
    atm_theta_daily = float(atm_call_row["theta"]) if atm_call_row is not None else 0.0
    atm_rho_1pct = float(atm_call_row["rho"]) if atm_call_row is not None else 0.0

    # Contract level values (100 shares)
    atm_theta_contract = atm_theta_daily * 100.0
    atm_vega_contract = atm_vega_1pct * 100.0

    # Gamma concentration check (is peak gamma significantly above chain median?)
    median_gamma = float(df["gamma"].median()) if not df.empty else 0.0
    gamma_ratio = (max_gamma_val / median_gamma) if median_gamma > 0 else 1.0
    gamma_description = f"Gamma concentrated at ${max_gamma_strike:.2f} ({max_gamma_val:.5f})" if gamma_ratio > 1.5 else f"Broad Gamma profile (ATM Gamma: {atm_gamma:.5f})"

    return {
        "atm_strike": atm_strike,
        "atm_call_delta": round(atm_call_delta, 4),
        "atm_put_delta": round(atm_put_delta, 4),
        "atm_gamma": round(atm_gamma, 5),
        "atm_vega_1pct": round(atm_vega_1pct, 4),                     # $/share per 1% IV
        "atm_vega_contract": round(atm_vega_contract, 2),              # $/contract per 1% IV
        "atm_theta_daily": round(atm_theta_daily, 4),                  # $/share/day
        "atm_theta_contract": round(atm_theta_contract, 2),            # $/contract/day
        "atm_rho_1pct": round(atm_rho_1pct, 4),                        # $/share per 1% r
        "max_gamma_strike": max_gamma_strike,
        "max_gamma_val": round(max_gamma_val, 5),
        "gamma_description": gamma_description,
        "units": {
            "delta": "per $1.00 spot price change",
            "gamma": "change in Delta per $1.00 spot price move",
            "vega": "$ change per 1% (0.01) IV move",
            "theta": "$ time decay per day",
            "rho": "$ change per 1% (0.01) interest rate move"
        }
    }

def generate_stress_test_matrix(
    spot_price: float,
    strike: float,
    option_type: str,
    T: float,
    r: float,
    base_iv: float,
    q: float = 0.0,
    spot_shocks: List[float] = [-0.20, -0.10, 0.0, 0.10, 0.20],
    vol_shocks: List[float] = [-0.50, -0.25, 0.0, 0.25, 0.50]
) -> Dict[str, Any]:
    """
    Generates a 2D matrix of option values, absolute P&L ($), and percentage returns (%)
    across Spot Price Shocks [-20%, -10%, 0%, +10%, +20%] and Volatility Shocks [-50%, -25%, 0%, +25%, +50%].
    Calculated strictly against the initial BSM option price.
    """
    base_price = bsm_price(spot_price, strike, T, r, base_iv, option_type, q)
    if base_price <= 1e-4:
        base_price = 1e-4

    matrix_prices = []
    matrix_pnl_dollar = []
    matrix_pnl_pct = []

    for v_shock in vol_shocks:
        row_prices = []
        row_dollar = []
        row_pnl = []
        new_iv = max(base_iv * (1.0 + v_shock), 0.001)
        for s_shock in spot_shocks:
            new_spot = max(spot_price * (1.0 + s_shock), 0.01)
            sim_price = bsm_price(new_spot, strike, T, r, new_iv, option_type, q)
            pnl_dollar = sim_price - base_price
            pnl_pct = (pnl_dollar / base_price) * 100.0
            
            row_prices.append(round(sim_price, 4))
            row_dollar.append(round(pnl_dollar, 4))
            row_pnl.append(round(pnl_pct, 2))

        matrix_prices.append(row_prices)
        matrix_pnl_dollar.append(row_dollar)
        matrix_pnl_pct.append(row_pnl)

    spot_labels = [f"{int(s*100):+d}%" for s in spot_shocks]
    vol_labels = [f"{int(v*100):+d}%" for v in vol_shocks]

    # Downside stress scenario (-20% Spot, +50% Vol) -> index [-1][0]
    downside_price = matrix_prices[-1][0]
    downside_dollar = matrix_pnl_dollar[-1][0]
    downside_pct = matrix_pnl_pct[-1][0]

    # Upside stress scenario (+20% Spot, -50% Vol) -> index [0][-1]
    upside_price = matrix_prices[0][-1]
    upside_dollar = matrix_pnl_dollar[0][-1]
    upside_pct = matrix_pnl_pct[0][-1]

    return {
        "strike": strike,
        "option_type": option_type.upper(),
        "base_price": round(base_price, 4),
        "spot_shocks": spot_labels,
        "vol_shocks": vol_labels,
        "price_matrix": matrix_prices,
        "pnl_dollar_matrix": matrix_pnl_dollar,
        "pnl_pct_matrix": matrix_pnl_pct,
        "extreme_downside": {
            "spot_shock": "-20%",
            "vol_shock": "+50%",
            "stressed_price": downside_price,
            "pnl_dollar": downside_dollar,
            "pnl_pct": downside_pct
        },
        "extreme_upside": {
            "spot_shock": "+20%",
            "vol_shock": "-50%",
            "stressed_price": upside_price,
            "pnl_dollar": upside_dollar,
            "pnl_pct": upside_pct
        }
    }
