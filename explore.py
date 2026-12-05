import pandas as pd
import matplotlib.pyplot as plt

# Load only the date and the case count
df = pd.read_csv("ohio.csv", usecols=["date", "num_cases"], parse_dates=["date"])
df = df.sort_values("date").set_index("date")

print("Rows:", len(df))
print("From", df.index.min().date(), "to", df.index.max().date())

# num_cases is a running TOTAL, so new cases per day = today - yesterday
df["new_cases"] = df["num_cases"].diff()

df["new_cases"].plot(figsize=(12, 4), title="Ohio: daily new COVID-19 cases")
plt.ylabel("New cases")
plt.tight_layout()
plt.savefig("daily_cases.png")
print("Saved daily_cases.png")