import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("ohio.csv", usecols=["date", "num_cases"], parse_dates=["date"])
df = df.sort_values("date").set_index("date")

# 1. Keep only the period when Ohio reported every day
df = df.loc["2020-03-19":"2022-02-28"]

# 2. Add the missing days back, filling the running total with a straight line
all_days = pd.date_range(df.index.min(), df.index.max(), freq="D")
print("Missing days filled in:", len(all_days) - len(df))
df = df.reindex(all_days).interpolate()
df.index.name = "date"

# 3. Daily new cases, plus a 7-day average to smooth out weekend dips
df["new_cases"] = df["num_cases"].diff()
df["avg_7day"] = df["new_cases"].rolling(7).mean()
df = df.dropna()

print("Days kept:", len(df))
print("Any negative days?", (df["new_cases"] < 0).sum())
print(df.tail())

df.to_csv("ohio_clean.csv")
print("Saved ohio_clean.csv")

ax = df["new_cases"].plot(figsize=(12, 4), alpha=0.4, label="Daily")
df["avg_7day"].plot(ax=ax, label="7-day average")
ax.set_title("Ohio daily new cases (daily reporting period)")
ax.legend()
plt.tight_layout()
plt.savefig("clean_cases.png")
print("Saved clean_cases.png")