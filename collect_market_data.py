from datetime import date
from pathlib import Path

import yfinance as yf

TICKER = "XU100.IS"
START = "2024-12-01"
END = date.today().isoformat()
OUTPUT = Path("data/market.csv")

market = yf.Ticker(TICKER).history(start=START, end=END, auto_adjust=False)
if market.empty:
    raise SystemExit("No data returned: check the internet connection and the ticker.")

market = market[["Close"]]
market.index = market.index.tz_localize(None)

market["return_pct"] = market["Close"].pct_change(fill_method=None) * 100
market["previous_return_pct"] = market["return_pct"].shift(1)

OUTPUT.parent.mkdir(exist_ok=True)
market.to_csv(OUTPUT, index_label="date", date_format="%Y-%m-%d")

print("Rows:", len(market))
print("First day:", market.index.min().date())
print("Last day:", market.index.max().date())
print("Missing closes:", market["Close"].isna().sum())
