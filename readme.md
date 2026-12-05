# Ohio COVID-19 Short-Term Case Prediction

Term project for Cloud Computing and Big Data (Dr. Feng Yu).
Author: neha narala and Yogitha chava

## Goal
Predict Ohio's daily new COVID-19 cases one week ahead.

## Data
`ohio.csv` from https://github.com/YSU-Data-Lab/coronavirus-dashboard.
Only March 2020 – February 2022 is used, since Ohio switched to weekly reporting after that.

## How to run
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python explore.py     # plot the raw data
    python clean.py       # clean data -> ohio_clean.csv
    python baseline.py    # simple baseline forecasts
    python arima.py       # ARIMA forecast for one test week
    python backtest.py    # test over 26 weeks

## Results
| Method | Avg MAPE (26 weeks) |
|--------|---------------------|
| Naive  | 33.9% |
| ARIMA  | 27.5% |

ARIMA beat the baseline in 18 of 26 weeks, but did poorly at the Omicron peak (Jan 2022).# covid-project
# covid-project
# covid-project
