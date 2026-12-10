import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from estimators.discrete_variations import estimate_hurst

df = pd.read_excel("OR.xlsx", header = 6)
df = df[["Date", "PX_LAST"]].copy()

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

df["return"] = df["PX_LAST"].pct_change()
df["Log_Return"] = np.log(df["PX_LAST"] / df["PX_LAST"].shift(1))

simple_returns = df["return"].dropna().to_numpy()
log_returns = df["Log_Return"].dropna().to_numpy() 
path_simple = np.concatenate(([0.0], np.cumsum(simple_returns)))
path_log = np.concatenate(([0.0], np.cumsum(log_returns)))

'''
print("Simple returns path:", path_simple[:5])
print("Log returns path:", path_log[:5])
print("Number of observations:", len(path_simple))
'''
max_scale = 10 
H_log_1, C_log_1 = estimate_hurst(path_log, max_scale, filter_type = "filter1")
H_log_2, C_log_2 = estimate_hurst(path_log, max_scale, filter_type = "filter2")
H_simple_1, C_simple_1 = estimate_hurst(path_simple, max_scale, filter_type = "filter1")
H_simple_2, C_simple_2 = estimate_hurst(path_simple, max_scale, filter_type = "filter2")


'''
print("\n" + "=" * 65)
print("GOLD - HURST EXPONENT ESTIMATION")
print("=" * 65)

print(f"{'Series':<20} | {'Filter':<15} | {'H estimated':>12}")
print("-" * 65)
print(f"{'H1 Log returns':<20} | {'(-1,1)':<15} | {H_log_1:>12.4f}")
print(f"{'H2 Log returns':<20} | {'(-1,2,-1)':<15} | {H_log_2:>12.4f}")
print(f"{'C1 Log returns':<20} | {'(-1,1)':<15} | {C_log_1:>12.4f}")
print(f"{'C2 Log returns':<20} | {'(-1,2,-1)':<15} | {C_log_2:>12.4f}")
print(f"{'H1 simple returns':<20} | {'(-1,1)':<15} | {H_simple_1:>12.4f}")
print(f"{'H2 simple returns':<20} | {'(-1,2,-1)':<15} | {H_simple_2:>12.4f}")
print(f"{'C1 simple returns':<20} | {'(-1,1)':<15} | {C_simple_1:>12.4f}")
print(f"{'C2 simple returns':<20} | {'(-1,2,-1)':<15} | {C_simple_2:>12.4f}")
'''

window = 21
df["Volatility"] = df["Log_Return"].rolling(window=window).std()
df["Volatility_Annualized"] = df["Volatility"] * np.sqrt(252)

volatility = df["Volatility"].dropna().to_numpy()

H_vol_1, C_vol_1 = estimate_hurst(volatility, max_scale, filter_type = "filter1")
H_vol_2, C_vol_2 = estimate_hurst(volatility, max_scale, filter_type = "filter2")

'''
print("\n" + "=" * 65)
print("GOLD - HURST VOLATILITY EXPONENT ESTIMATION")
print("=" * 65)

print(f"{'Series':<20} | {'Filter':<15} | {'H estimated':>12}")
print("-" * 65)
print(f"{'H1 Volatility':<20} | {'(-1,1)':<15} | {H_vol_1:>12.4f}")
print(f"{'H2 Volatility':<20} | {'(-1,2,-1)':<15} | {H_vol_2:>12.4f}")
print(f"{'C1 Volatility':<20} | {'(-1,1)':<15} | {C_vol_1:>12.4f}")
print(f"{'C2 Volatility':<20} | {'(-1,2,-1)':<15} | {C_vol_2:>12.4f}")
'''
np.random.seed(42)
returns_simulated = np.random.normal(loc = 0, scale = 1, size = 1783)
volatility_simulated = pd.Series(returns_simulated).rolling(window=21).std().dropna().to_numpy()
H_vol_sim_1, C_vol_sim_1 = estimate_hurst(volatility_simulated, max_scale, filter_type = "filter1")
H_vol_sim_2, C_vol_sim_2 = estimate_hurst(volatility_simulated, max_scale, filter_type = "filter2")

'''
print("\n" + "=" * 65)
print("GOLD - HURST VOLATILITY SIMULATED EXPONENT ESTIMATION")
print("=" * 65)

print(f"{'Series':<20} | {'Filter':<15} | {'H estimated':>12}")
print("-" * 65)
print(f"{'H1 Volatility simulated':<20} | {'(-1,1)':<15} | {H_vol_sim_1:>12.4f}")
print(f"{'H2 Volatility simulated':<20} | {'(-1,2,-1)':<15} | {H_vol_sim_2:>12.4f}")
print(f"{'C1 Volatility simulated':<20} | {'(-1,1)':<15} | {C_vol_sim_1:>12.4f}")
print(f"{'C2 Volatility simulated':<20} | {'(-1,2,-1)':<15} | {C_vol_sim_2:>12.4f}")
'''

np.random.seed(42)
M=10000
H_MC_filter1 = []
H_MC_filter2 = []

for i in range(M) :
    returns_simulated_MC = np.random.normal(loc = 0, scale = 1, size = 1783)
    volatility_simulated_MC = pd.Series(returns_simulated_MC).rolling(window=21).std().dropna().to_numpy()
    H_MC_1, C_MC_1 = estimate_hurst(volatility_simulated_MC, max_scale, filter_type = "filter1")
    H_MC_2, C_MC_2 = estimate_hurst(volatility_simulated_MC, max_scale, filter_type = "filter2")
    H_MC_filter1.append(H_MC_1)
    H_MC_filter2.append(H_MC_2)

mean_H_MC_1 = np.mean(H_MC_filter1)
std_H_MC_1 = np.std(H_MC_filter1, ddof = 1)

mean_H_MC_2 = np.mean(H_MC_filter2)
std_H_MC_2 = np.std(H_MC_filter2, ddof = 1)

'''
print("\n" + "=" * 65)
print("MONTE CARLO - HURST VOLATILITY ESTIMATION (M = 10000)")
print("=" * 65)

print(f"{'Filter':<20} | {'Mean H':>12} | {'Std H':>12}")
print("-" * 65)
print(f"{'(-1,1)':<20} | {mean_H_MC_1:>12.4f} | {std_H_MC_1:>12.4f}")
print(f"{'(-1,2,-1)':<20} | {mean_H_MC_2:>12.4f} | {std_H_MC_2:>12.4f}")
'''
H_MC_filter1 = np.array(H_MC_filter1)
H_MC_filter2 = np.array(H_MC_filter2)

p_value_1 = (1 + np.sum(H_MC_filter1 >= H_vol_1)) / (M + 1)
p_value_2 = (1 + np.sum(H_MC_filter2 >= H_vol_2)) / (M + 1)

print("\n" + "=" * 75)
print("MONTE CARLO - EMPIRICAL P-VALUES (GOLD VOLATILITY)")
print("=" * 75)

print(f"{'Filter':<15} | {'H Gold':>12} | {'Mean H MC':>12} | {'P-value':>12}")
print("-" * 75)
print(f"{'(-1,1)':<15} | {H_vol_1:>12.4f} | {mean_H_MC_1:>12.4f} | {p_value_1:>12.4f}")
print(f"{'(-1,2,-1)':<15} | {H_vol_2:>12.4f} | {mean_H_MC_2:>12.4f} | {p_value_2:>12.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

filters = [
    (H_MC_filter1, H_vol_1, mean_H_MC_1, "Filter (-1,1)"),
    (H_MC_filter2, H_vol_2, mean_H_MC_2, "Filter (-1,2,-1)")
]

for ax, (H_MC, H_gold, H_mean, filter_name) in zip(axes, filters):

    # Monte Carlo distribution
    ax.hist(H_MC, bins=50, density=True, alpha=0.7,
            color="steelblue", edgecolor="white",
            label="Monte Carlo distribution")

    # Gold Hurst estimate
    ax.axvline(H_gold, color="red", linestyle="--",
               linewidth=2, label=f"Gold H = {H_gold:.4f}")

    # Monte Carlo mean
    ax.axvline(H_mean, color="black", linestyle=":",
               linewidth=2, label=f"MC Mean = {H_mean:.4f}")

    ax.set_title(filter_name)
    ax.set_xlabel("Estimated Hurst exponent")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    f"Gold Volatility - Monte Carlo Hurst Estimation (M = {M})",
    fontsize=14
)

plt.tight_layout()
plt.savefig("gold_volatility_monte_carlo.png", dpi=300, bbox_inches="tight")
plt.show()
