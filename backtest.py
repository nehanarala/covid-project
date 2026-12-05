import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

df = pd.read_csv("ohio_clean.csv", parse_dates=["date"], index_col="date")
y = df["new_cases"].asfreq("D")

def mape(actual, pred):
    return np.mean(np.abs((actual - pred) / actual)) * 100

def arima_forecast(history):
    model = SARIMAX(np.log(history[-180:]), order=(1, 1, 1),
                    seasonal_order=(1, 0, 1, 7))
    return np.exp(model.fit(disp=False).forecast(7)).values

def naive_forecast(history):
    return np.repeat(history.iloc[-1], 7)

# Test on each of the last 26 weeks, one week at a time
rows = []
n_weeks = 26
for w in range(n_weeks, 0, -1):
    cut = len(y) - 7 * w           # everything before "cut" is history
    history = y[:cut]
    actual = y[cut:cut + 7].values

    rows.append({
        "week_start": y.index[cut].date(),
        "naive": mape(actual, naive_forecast(history)),
        "arima": mape(actual, arima_forecast(history)),
    })
    print(f"Week of {rows[-1]['week_start']}:  naive {rows[-1]['naive']:5.1f}%   "
          f"arima {rows[-1]['arima']:5.1f}%")

results = pd.DataFrame(rows).set_index("week_start")
results.to_csv("backtest_results.csv")

print(f"\nAverage MAPE over {n_weeks} weeks:")
print(f"  naive: {results['naive'].mean():.1f}%")
print(f"  arima: {results['arima'].mean():.1f}%")
print(f"ARIMA was better in {(results['arima'] < results['naive']).sum()} of {n_weeks} weeks")

ax = results.plot(kind="bar", figsize=(12, 4))
ax.set_ylabel("MAPE (%) - lower is better")
ax.set_title("7-day forecast error, week by week")
plt.tight_layout()
plt.savefig("backtest.png")
print("Saved backtest.png")