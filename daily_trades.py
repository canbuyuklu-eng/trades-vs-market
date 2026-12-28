import pandas as pd

trades = pd.read_csv("trades.csv", usecols=["date", "side"])
trades["date"] = pd.to_datetime(trades["date"], format="%Y-%m-%d", errors="raise")
trades["side"] = trades["side"].str.strip().str.upper()

if trades["date"].isna().any() or not trades["side"].isin(["BUY", "SELL"]).all():
    raise ValueError("Each trade needs a date and a BUY or SELL side.")

trades["buy"] = (trades["side"] == "BUY").astype(int)
trades["sell"] = (trades["side"] == "SELL").astype(int)
daily = trades.groupby("date")[["buy", "sell"]].max()
daily.to_csv("daily_trades.csv")
