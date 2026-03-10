import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ==========================================
# CRITICAL MAC FIX: DISABLE POP-UP WINDOW
# ==========================================
import matplotlib
matplotlib.use('Agg') # This prevents the macOS 26/16 abort error

# ==========================================
# STEP 1: DATA ACQUISITION
# ==========================================
print("Step 1: Downloading market data...")
btc = yf.download("BTC-USD", start="2016-01-01", end="2021-12-31", auto_adjust=True)
gold = yf.download("GC=F", start="2016-01-01", end="2021-12-31", auto_adjust=True)

# ====================================================================
# DATASET INSPECTION BLOCK (BITCOIN & GOLD)
# ====================================================================

# --- BITCOIN SECTION ---
print("\n" + "="*60)
print("BITCOIN: FIRST 50 DAYS (2016) & LAST 50 DAYS (2021)")
print("="*60)
print(btc[['Close']].head(50)) 
print("...")
print(btc[['Close']].tail(50)) 

# --- GOLD SECTION ---
print("\n" + "="*60)
print("GOLD: FIRST 50 DAYS (2016) & LAST 50 DAYS (2021)")
print("="*60)
print(gold[['Close']].head(50)) 
print("...")
print(gold[['Close']].tail(50)) 
print("\n" + "="*60)

# --- EXPORT TO CSV FILES ---
btc.to_csv("Complete_Bitcoin_Data.csv")
gold.to_csv("Complete_Gold_Data.csv")

print("\n[SUCCESS] Full datasets saved to 'Complete_Bitcoin_Data.csv' and 'Complete_Gold_Data.csv'")
# ====================================================================

# ==========================================
# STEP 2: CALCULATE LOG RETURNS
# ==========================================
print("Step 2: Processing returns...")
btc_close = btc['Close']
gold_close = gold['Close']

btc['Returns'] = np.log(btc_close / btc_close.shift(1))
gold['Returns'] = np.log(gold_close / gold_close.shift(1))

btc_ret = btc['Returns'].dropna()
gold_ret = gold['Returns'].dropna()

# ==========================================
# STEP 3: ESTIMATE PROBABILITY DISTRIBUTION
# ==========================================
mu_btc = btc_ret.mean()
sigma_btc = btc_ret.std()

# ==========================================
# STEP 4: MATHEMATICAL SIMULATION
# ==========================================
threshold = -0.05
gamma = norm.cdf(threshold, mu_btc, sigma_btc)
print("-" * 30)
print(f"Calculated Daily Crash Probability (Gamma): {float(gamma):.4f}")

# Deterministic Decision Rule
if gamma >= 0.05:
    delta = 1.0  # Safe Mode
else:
    delta = 0.2  # Active Mode

print(f"Deterministic Delta Triggered: {delta}")
print("-" * 30)

# ==========================================
# STEP 5: PORTFOLIO SIMULATION
# ==========================================
w_equal = np.array([0.5, 0.5])
w_optimal = np.array([0.7, 0.3])
w_final = delta * w_equal + (1 - delta) * w_optimal

common_dates = btc_ret.index.intersection(gold_ret.index)
p_ret = (w_final[0] * btc_ret.loc[common_dates]) + (w_final[1] * gold_ret.loc[common_dates])
portfolio_value = (1 + p_ret).cumprod()

# ==========================================
# STEP 6: VISUALIZATION (SAVE TO FILE)
# ==========================================
print("Step 3: Creating and saving graphs...")
plt.figure(figsize=(14, 6))

# Subplot 1: PDF (The Bell Curve)
plt.subplot(1, 2, 1)
plt.hist(btc_ret, bins=50, density=True, alpha=0.6, color='#a2d2ff', label='Actual BTC Returns')
x = np.linspace(float(mu_btc) - 4*float(sigma_btc), float(mu_btc) + 4*float(sigma_btc), 100)
plt.plot(x, norm.pdf(x, float(mu_btc), float(sigma_btc)), color='#ff0000', lw=2, label='Normal Distribution Model')
plt.axvline(threshold, color='black', linestyle='--', label='Crash Threshold (-5%)')
plt.title("Return Distribution & Probability Density")
plt.legend()

# Subplot 2: Portfolio Growth
plt.subplot(1, 2, 2)
plt.plot(portfolio_value, color='#2a9d8f', lw=1.5)
plt.title("Portfolio Cumulative Value (Deterministic Baseline)")
plt.xlabel("Timeline")
plt.ylabel("Growth (starting at $1)")

plt.tight_layout()

# SAVE THE FILE
output_filename = "FINAL_PORTFOLIO_GRAPH.png"
plt.savefig(output_filename, dpi=300) 
print(f"DONE! Your graph is saved as: {output_filename}")
print(f"Open your folder: /Users/dvijdesai/Desktop/CSE400 PPT/Assignment/")