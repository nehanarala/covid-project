import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")  # hide statsmodels' routine fitting messages

df = pd.read_csv("ohio_clean.csv", parse_dates=["date"], index_col="date")
y = df["new_cases"].asfreq("D")

# Same split as the baseline: hide the last 7 days
train = y[:-7]
test = y[-7:]

# Use the last 180 days. Older data is from a different wave.
recent = train[-180:]

# Model the LOG of cases: waves grow and shrink by percentages
model = SARIMAX(np.log(recent), order=(1, 1, 1), seasonal_order=(1, 0, 1, 7))
fit = model.fit(disp=False)

# Forecast 7 days, then undo the log
forecast = np.exp(fit.forecast(7))

mae = np.mean(np.abs(test.values - forecast.values))
mape = np.mean(np.abs((test.values - forecast.values) / test.values)) * 100

print(pd.DataFrame({"actual": test.values, "forecast": forecast.values.round()},
                   index=test.index.date))
print(f"\nARIMA:  MAE {mae:.0f}   MAPE {mape:.1f}%")
print("Best baseline was: MAE 442   MAPE 36.7%")

ax = y[-60:].plot(figsize=(12, 4), label="Actual", marker=".")
forecast.plot(ax=ax, label="ARIMA forecast", marker="o")
ax.axvline(test.index[0], color="gray", linestyle="--")
ax.set_title("Ohio daily cases: 7-day ARIMA forecast vs. actual")
ax.legend()
plt.tight_layout()
plt.savefig("arima_forecast.png")
print("Saved arima_forecast.png")