import pandas as pd
import numpy as np

df = pd.read_csv("ohio_clean.csv", parse_dates=["date"], index_col="date")
y = df["new_cases"]

# Hide the last 7 days. The forecast only sees "train" and has to guess "test".
train = y[:-7]
test = y[-7:]
print("Train:", train.index.min().date(), "to", train.index.max().date())
print("Test: ", test.index.min().date(), "to", test.index.max().date())

def mae(actual, pred):
    return np.mean(np.abs(actual - pred))

def mape(actual, pred):
    return np.mean(np.abs((actual - pred) / actual)) * 100

# Baseline 1: every day next week = the last day we saw
naive = np.repeat(train.iloc[-1], 7)

# Baseline 2: every day next week = the average of the last 7 days
avg = np.repeat(train[-7:].mean(), 7)

# Baseline 3: each day = the same weekday last week (copies the weekly pattern)
seasonal = train[-7:].values

results = pd.DataFrame({
    "actual": test.values,
    "naive": naive,
    "avg_7": avg.round(),
    "same_weekday": seasonal,
}, index=test.index.date)
print("\n", results)

print("\nMethod          MAE     MAPE")
for name in ["naive", "avg_7", "same_weekday"]:
    print(f"{name:14} {mae(test.values, results[name].values):6.0f}  "
          f"{mape(test.values, results[name].values):5.1f}%")