# ============================================================
# IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. LOAD AND PREPROCESS BLOOMBERG DATA
# ============================================================

# Load the Excel file containing historical gold prices.
# header=6 indicates that the column names are on Excel row 7.
df = pd.read_excel("OR.xlsx", header=6)

# Keep only the date and closing price (PX_LAST) columns.
# .copy() creates an independent DataFrame.
df = df[["Date", "PX_LAST"]].copy()

# Convert the Date column to datetime format.
df["Date"] = pd.to_datetime(df["Date"])

# Sort observations chronologically (oldest to newest).
# Reset the index after sorting.
df = df.sort_values("Date").reset_index(drop=True)

'''
print(df.head())
print("\nNombre d'observations :", len(df))
print("\nValeurs manquantes :")
print(df.isna().sum())
'''


# ============================================================
# 2. COMPUTE SIMPLE AND LOGARITHMIC RETURNS
# ============================================================

# Simple return:
# R_t = (P_t / P_{t-1}) - 1
# pct_change() computes the percentage change between consecutive prices.
df["return"] = df["PX_LAST"].pct_change()

# Logarithmic return:
# r_t = ln(P_t / P_{t-1})
# shift(1) moves prices down by one row to obtain P_{t-1}.
# Log returns are additive over time.
df["Log_Return"] = np.log(df["PX_LAST"] / df["PX_LAST"].shift(1))

'''
print("\nFIRST 10 OBSERVATIONS")
print(df.head(10))

print("\nMISSING VALUES")
print(df.isna().sum())
'''


# ============================================================
# 3. COMPUTE HISTORICAL VOLATILITY
# ============================================================

# Rolling window of 21 observations (approximately one trading month).
window = 21

# Daily historical volatility:
# sigma_t = sqrt(1/(n-1) * sum((r_i - mean(r))^2))
#
# rolling(window=21) selects the last 21 log returns.
# std() computes their sample standard deviation (ddof=1).
df["Volatility"] = df["Log_Return"].rolling(window=window).std()

# Annualized historical volatility:
# sigma_annual = sigma_daily * sqrt(252)
#
# 252 represents the approximate number of trading days per year.
df["Volatility_Annualized"] = df["Volatility"] * np.sqrt(252)

'''
print("\nFIRST 25 OBSERVATIONS")
print(df.head(25))

print("\nMISSING VALUES")
print(df.isna().sum())
'''


# ============================================================
# 4. VISUALIZE FINANCIAL TIME SERIES
# ============================================================

# Create a figure containing three vertically stacked plots.
# figsize=(12, 10) defines the figure dimensions in inches.
fig, axes = plt.subplots(3, 1, figsize=(12, 10))


# ------------------------------------------------------------
# 4.1 SIMPLE RETURNS
# ------------------------------------------------------------

# Plot simple returns against observation dates.
axes[0].plot(df["Date"], df["return"])

axes[0].set_title("Gold - Simple Returns")
axes[0].set_ylabel("Return")
axes[0].grid(True, alpha=0.3)


# ------------------------------------------------------------
# 4.2 LOGARITHMIC RETURNS
# ------------------------------------------------------------

# Plot logarithmic returns against observation dates.
axes[1].plot(df["Date"], df["Log_Return"])

axes[1].set_title("Gold - Log Returns")
axes[1].set_ylabel("Log Return")
axes[1].grid(True, alpha=0.3)


# ------------------------------------------------------------
# 4.3 ANNUALIZED ROLLING VOLATILITY
# ------------------------------------------------------------

# Plot the annualized historical volatility estimated
# using a rolling window of 21 observations.
axes[2].plot(df["Date"], df["Volatility_Annualized"])

axes[2].set_title("Gold - 21-Day Rolling Volatility")
axes[2].set_ylabel("Annualized Volatility")
axes[2].grid(True, alpha=0.3)


# ============================================================
# 5. DISPLAY FIGURES
# ============================================================

# Automatically adjust spacing between the three plots.
plt.tight_layout()

# Display the figure.
plt.show()
