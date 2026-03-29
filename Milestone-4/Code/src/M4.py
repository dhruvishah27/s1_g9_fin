import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import matplotlib


matplotlib.use('Agg') 


print("Step 1: Downloading and Aligning Data...")
btc = yf.download("BTC-USD", start="2016-01-01", end="2021-12-31", auto_adjust=True)
gold = yf.download("GC=F", start="2016-01-01", end="2021-12-31", auto_adjust=True)


btc['Returns'] = np.log(btc['Close'] / btc['Close'].shift(1))
gold['Returns'] = np.log(gold['Close'] / gold['Close'].shift(1))


combined = pd.concat([btc['Returns'], gold['Returns']], axis=1).dropna()
combined.columns = ['BTC_Ret', 'Gold_Ret']

btc_clean = combined['BTC_Ret'].values
gold_clean = combined['Gold_Ret'].values
num_days = len(combined)

mu_btc = btc_clean.mean()
sigma_btc = btc_clean.std()
gamma = norm.cdf(-0.05, mu_btc, sigma_btc) 

initial_investment = 1000
w_opt_btc, w_opt_gold = 0.7, 0.3 
w_eq_btc, w_eq_gold = 0.5, 0.5   


num_simulations = 1000 
all_paths = []
all_random_returns = [] 
win_counter = 0

print(f"Step 2: Running {num_simulations} simulations...")

for i in range(num_simulations):

    u_noise = np.random.uniform(0, 1, num_days)
    random_btc_returns = norm.ppf(u_noise, loc=mu_btc, scale=sigma_btc)
    
    if i < 20: 
        all_random_returns.extend(random_btc_returns)
    
    random_trigger = np.random.uniform(0, 1, num_days)
    delta_series = np.where(random_trigger < gamma, 0.2, 1.0) 
    

    w_btc_ts = (delta_series * w_eq_btc) + ((1 - delta_series) * w_opt_btc)
    w_gold_ts = (delta_series * w_eq_gold) + ((1 - delta_series) * w_opt_gold)
    

    p_ret = (random_btc_returns * w_btc_ts) + (gold_clean * w_gold_ts)
    strategy_path = initial_investment * (1 + p_ret).cumprod()
    all_paths.append(strategy_path)


    benchmark_path = initial_investment * (1 + random_btc_returns).cumprod()
    if strategy_path[-1] > benchmark_path[-1]:
        win_counter += 1


all_paths_np = np.array(all_paths)
expected_path = np.mean(all_paths_np, axis=0)
upper_bound = np.percentile(all_paths_np, 95, axis=0) 
lower_bound = np.percentile(all_paths_np, 5, axis=0)  
success_rate = (win_counter / num_simulations) * 100


print("Step 3: Creating Plots...")


plt.figure(figsize=(8, 6))
plt.hist(all_random_returns, bins=70, density=True, alpha=0.5, color='#a2d2ff', label='M4 Generated Samples')
x_plot = np.linspace(mu_btc - 4*sigma_btc, mu_btc + 4*sigma_btc, 100)
plt.plot(x_plot, norm.pdf(x_plot, mu_btc, sigma_btc), color='red', lw=2, label='Theoretical Normal Model')
plt.axvline(-0.05, color='black', linestyle='--', label='Crash Threshold (-5%)')
plt.title("Graph 1: Statistical Verification of Randomization")
plt.legend()
plt.savefig("Graph_1_Verification.png")


plt.figure(figsize=(10, 6))
for i in range(0, num_simulations, 10): 
    plt.plot(combined.index, all_paths[i], color='grey', alpha=0.05)
plt.plot(combined.index, expected_path, color='#0077b6', linewidth=2, label='Expected Path (Avg)')
plt.fill_between(combined.index, lower_bound, upper_bound, color='#0077b6', alpha=0.2, label='90% Confidence Interval')
plt.title("Graph 2: Stochastic Portfolio Projection (1000 Trials)")
plt.ylabel("Portfolio Value ($)")
plt.legend()
plt.savefig("Graph_2_Confidence_Cloud.png")


plt.figure(figsize=(10, 6))
for i in range(0, num_simulations, 10):
    plt.plot(combined.index, all_paths[i], color='grey', alpha=0.05)
plt.plot(combined.index, expected_path, color='tab:blue', linewidth=3, label='Strategy (Expected)')
plt.title(f"Graph 3: Portfolio Success: {win_counter}/{num_simulations} Wins ({success_rate:.1f}%)")
plt.ylabel("Value ($)")
plt.legend()
plt.savefig("Graph_3_Win_Rate.png")


print("\n" + "="*45)
print(f"      MILESTONE 4 SIMULATION COMPLETE      ")
print("="*45)
print(f"Initial Investment:  ${initial_investment}")
print(f"Total Time Horizon:  {num_days} days")
print(f"Average Final Money: ${expected_path[-1]:.2f}")
print(f"Win Count vs B&H:    {win_counter} / {num_simulations}")
print(f"Success Probability: {success_rate:.2f}%")
print("="*45)
print("Files saved: Graph_1_Verification.png, Graph_2_Confidence_Cloud.png, Graph_3_Win_Rate.png")


print("\nStep 5: Exporting Datasheet to CSV...")
datasheet = pd.DataFrame({
    'Date': combined.index,
    'Expected_Wealth': expected_path,
    'Upper_95th_Percentile': upper_bound,
    'Lower_5th_Percentile': lower_bound
})
datasheet.to_csv("M4_Final_Datasheet.csv", index=False)
print("File saved: M4_Final_Datasheet.csv")