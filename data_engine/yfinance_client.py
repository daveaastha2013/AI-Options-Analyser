import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, date
from typing import Dict, Any, Tuple, List, Optional
from quant_engine.black_scholes import bsm_greeks
from quant_engine.iv_solver import calculate_implied_volatility
from config import DEFAULT_RISK_FREE_RATE, DEFAULT_DIVIDEND_YIELD, TREASURY_BILL_TICKER

def fetch_risk_free_rate() -> float:
    """
    Fetches the 13-week Treasury Bill yield (^IRX) from Yahoo Finance.
    Returns rate as a decimal (e.g., 0.045 for 4.5%).
    Falls back to DEFAULT_RISK_FREE_RATE on failure.
    """
    rate = DEFAULT_RISK_FREE_RATE
    source = f"Default fallback ({DEFAULT_RISK_FREE_RATE*100:.2f}%)"
    try:
        irx = yf.Ticker(TREASURY_BILL_TICKER)
        hist = irx.history(period="5d")
        if not hist.empty and "Close" in hist.columns:
            latest_rate = hist["Close"].iloc[-1]
            if not np.isnan(latest_rate) and 0.0 <= latest_rate <= 20.0:
                rate = float(latest_rate / 100.0)
                source = f"Fetched ^IRX ({rate*100:.2f}%)"
    except Exception as e:
        print(f"[Warning] Failed to fetch ^IRX rate: {e}. Using default {DEFAULT_RISK_FREE_RATE}.")
    
    print(f"[Data Engine] Risk-Free Rate (r): {rate*100:.2f}% | Source: {source}")
    return rate

def fetch_stock_quote(ticker_symbol: str) -> Dict[str, Any]:
    """
    Fetches current stock spot price, company name, dividend yield, and available option expirations.
    Performs validation on spot price and dividend yield.
    """
    ticker_symbol = ticker_symbol.strip().upper()
    ticker = yf.Ticker(ticker_symbol)
    
    # Extract info dictionary safely
    info = {}
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    spot_price = (
        info.get("currentPrice") or
        info.get("regularMarketPrice") or
        info.get("previousClose")
    )

    # Fallback to history if info is missing spot price
    if spot_price is None or spot_price <= 0 or np.isnan(spot_price):
        try:
            hist = ticker.history(period="5d")
            if not hist.empty and "Close" in hist.columns:
                spot_price = float(hist["Close"].iloc[-1])
        except Exception:
            pass

    if spot_price is None or spot_price <= 0 or np.isnan(spot_price):
        raise ValueError(f"Unable to fetch valid spot price for ticker '{ticker_symbol}'.")

    company_name = info.get("shortName") or info.get("longName") or ticker_symbol

    # Validate and convert Dividend Yield
    div_rate = info.get("dividendRate")
    raw_div_yield = info.get("dividendYield")

    div_yield = 0.0
    div_source = "No dividend recorded (0.0%)"

    if div_rate is not None and not np.isnan(div_rate) and div_rate > 0 and spot_price > 0:
        div_yield = float(div_rate / spot_price)
        div_source = f"dividendRate (${div_rate:.2f} / spot ${spot_price:.2f})"
    elif raw_div_yield is not None and not np.isnan(raw_div_yield) and raw_div_yield > 0:
        raw_val = float(raw_div_yield)
        # yfinance dividendYield formatting check:
        # e.g., raw_val = 0.44 means 0.44% for NVDA -> 0.0044
        # e.g., raw_val = 4.4 means 4.4% -> 0.044
        if raw_val > 0.50:
            div_yield = raw_val / 100.0
        elif raw_val > 0.15:
            div_yield = raw_val / 100.0
        else:
            div_yield = raw_val
        div_source = f"yfinance dividendYield ({raw_val})"

    # Sanity check: Yield > 20% is unrealistic for normal equities
    if div_yield > 0.20 or div_yield < 0.0 or np.isnan(div_yield):
        print(f"[Warning] Unreasonable dividend yield ({div_yield*100:.2f}%). Falling back to q = 0.0.")
        div_yield = 0.0
        div_source = "Fallback q=0.0 (unreliable raw yield)"

    print(f"[Data Engine] {ticker_symbol} Spot Price: ${spot_price:.2f} | Dividend Yield (q): {div_yield*100:.4f}% | Source: {div_source}")

    # Expirations
    expirations = ()
    try:
        expirations = ticker.options or ()
    except Exception:
        expirations = ()

    return {
        "symbol": ticker_symbol,
        "company_name": company_name,
        "spot_price": float(spot_price),
        "dividend_yield": float(div_yield),
        "expirations": list(expirations)
    }

def fetch_option_chain_data(
    ticker_symbol: str,
    expiration_date: str,
    r: Optional[float] = None,
    q: Optional[float] = None
) -> Dict[str, Any]:
    """
    Fetches option chain for a given ticker and expiration date.
    Enriches option rows with calculated BSM Prices, 5 Greeks, and High-Precision IVs.
    Performs market data validation on all option chain inputs.
    """
    quote = fetch_stock_quote(ticker_symbol)
    spot_price = quote["spot_price"]
    
    if r is None:
        r = fetch_risk_free_rate()
    if q is None:
        q = quote["dividend_yield"]

    # Validate risk-free rate bounds
    if r < 0.0 or r > 0.20 or np.isnan(r):
        print(f"[Warning] Invalid risk-free rate r={r}. Falling back to default {DEFAULT_RISK_FREE_RATE}.")
        r = DEFAULT_RISK_FREE_RATE

    # Calculate time to expiration T in years
    try:
        exp_dt = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"Invalid expiration date format '{expiration_date}'. Must be YYYY-MM-DD.")

    today = date.today()
    days_to_exp = (exp_dt - today).days
    if days_to_exp <= 0:
        days_to_exp = 1  # Intraday / same day expiry handling

    T = days_to_exp / 365.0

    ticker = yf.Ticker(quote["symbol"])
    try:
        option_chain = ticker.option_chain(expiration_date)
    except Exception as e:
        raise RuntimeError(f"Failed to fetch option chain for {ticker_symbol} on {expiration_date}: {e}")

    calls = option_chain.calls.copy() if option_chain.calls is not None else pd.DataFrame()
    puts = option_chain.puts.copy() if option_chain.puts is not None else pd.DataFrame()

    if calls.empty and puts.empty:
        raise RuntimeError(f"No options available for {ticker_symbol} on {expiration_date}.")

    calls["optionType"] = "call"
    puts["optionType"] = "put"

    combined = pd.concat([calls, puts], ignore_index=True)

    # Process and enrich each row with data validation
    enriched_rows = []
    for _, row in combined.iterrows():
        strike = float(row["strike"]) if "strike" in row and not np.isnan(row["strike"]) else 0.0
        if strike <= 0:
            continue  # Skip invalid strikes

        opt_type = str(row["optionType"]).lower()
        bid = float(row["bid"]) if "bid" in row and not np.isnan(row["bid"]) and row["bid"] >= 0 else 0.0
        ask = float(row["ask"]) if "ask" in row and not np.isnan(row["ask"]) and row["ask"] >= 0 else 0.0
        last_price = float(row["lastPrice"]) if "lastPrice" in row and not np.isnan(row["lastPrice"]) and row["lastPrice"] >= 0 else 0.0
        
        # Determine clean market price
        if bid > 0 and ask > 0:
            market_price = (bid + ask) / 2.0
        elif last_price > 0:
            market_price = last_price
        elif ask > 0:
            market_price = ask
        elif bid > 0:
            market_price = bid
        else:
            market_price = 0.0

        yf_iv = float(row["impliedVolatility"]) if "impliedVolatility" in row and not np.isnan(row["impliedVolatility"]) else 0.0

        # Calculate high-precision IV using our solver
        calc_iv = calculate_implied_volatility(market_price, spot_price, strike, T, r, opt_type, q)
        if np.isnan(calc_iv) or calc_iv <= 0:
            calc_iv = yf_iv if yf_iv > 0 else 0.20

        # Compute BSM Price & Analytical 5 Greeks using calc_iv
        bsm_res = bsm_greeks(spot_price, strike, T, r, calc_iv, opt_type, q)

        volume = int(row["volume"]) if "volume" in row and not np.isnan(row["volume"]) else 0
        open_interest = int(row["openInterest"]) if "openInterest" in row and not np.isnan(row["openInterest"]) else 0

        # In-the-money flag
        itm = (spot_price > strike) if opt_type == "call" else (spot_price < strike)

        enriched_rows.append({
            "contractSymbol": row.get("contractSymbol", ""),
            "strike": strike,
            "optionType": opt_type,
            "bid": bid,
            "ask": ask,
            "mid": round(market_price, 4),
            "lastPrice": last_price,
            "bsmPrice": round(bsm_res.price, 4),
            "volume": volume,
            "openInterest": open_interest,
            "impliedVolatility": round(calc_iv, 4),
            "delta": round(bsm_res.delta, 4),
            "gamma": round(bsm_res.gamma, 5),
            "vega": round(bsm_res.vega_1pct, 4),        # Scaled per 1% (0.01) vol change ($/share)
            "theta": round(bsm_res.theta_daily, 4),     # Daily Theta ($/share/day)
            "rho": round(bsm_res.rho_1pct, 4),          # Scaled per 1% (0.01) interest rate change ($/share)
            "inTheMoney": itm
        })

    df = pd.DataFrame(enriched_rows)

    return {
        "symbol": quote["symbol"],
        "company_name": quote["company_name"],
        "spot_price": spot_price,
        "expiration_date": expiration_date,
        "days_to_expiration": days_to_exp,
        "T_years": T,
        "risk_free_rate": r,
        "dividend_yield": q,
        "options_df": df
    }
