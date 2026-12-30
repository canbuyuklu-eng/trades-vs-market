from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
columns = ["market", "date", "side", "previous_session", "previous_return_pct", "date_status"]
trades = pd.read_csv(folder / "MyTradeData.csv", usecols=columns)

if trades.empty or trades.isna().any().any():
    raise ValueError("Check the input file for missing data.")

trades["date"] = pd.to_datetime(trades["date"], format="%Y-%m-%d")
trades["previous_session"] = pd.to_datetime(trades["previous_session"], format="%Y-%m-%d")
trades["previous_return_pct"] = pd.to_numeric(trades["previous_return_pct"])

if not trades["market"].isin(["BIST", "US"]).all() or not trades["side"].isin(["BUY", "SELL"]).all():
    raise ValueError("Check the market and side columns.")
if not trades["date_status"].isin(["matched", "review"]).all():
    raise ValueError("Check the date status.")
if not (trades["previous_session"] < trades["date"]).all():
    raise ValueError("The previous session must come before the recorded date.")

keys = ["market", "date"]
details = ["previous_session", "previous_return_pct", "date_status"]
if (trades.groupby(keys)[details].nunique() > 1).any().any():
    raise ValueError("Conflicting session data for the same market and date.")

trades["buy"] = (trades["side"] == "BUY").astype(int)
trades["sell"] = (trades["side"] == "SELL").astype(int)
daily = trades.groupby(keys + details, as_index=False)[["buy", "sell"]].max()

output = folder / "data"
output.mkdir(exist_ok=True)
daily.to_csv(output / "daily_trades.csv", index=False, float_format="%.6f")

print("Orders:", len(trades))
print("Orders flagged for review:", (trades["date_status"] == "review").sum())
print("Distinct statement dates by market:")
print(daily.groupby("market").size().to_string())
