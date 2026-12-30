from pathlib import Path
import pandas as pd

data = Path(__file__).resolve().parent / "data"
if not (data / "daily_trades.csv").exists():
    raise FileNotFoundError("Run daily_trades.py first.")

daily = pd.read_csv(data / "daily_trades.csv")
keys = ["market", "previous_session"]

if (daily.groupby(keys)["previous_return_pct"].nunique() > 1).any():
    raise ValueError("Conflicting returns for the same market session.")

matched = daily["date_status"] == "matched"
daily["buy_matched"] = daily["buy"].where(matched, 0)
daily["sell_matched"] = daily["sell"].where(matched, 0)
daily = daily.rename(columns={"buy": "buy_all", "sell": "sell_all"})

flags = ["buy_all", "sell_all", "buy_matched", "sell_matched"]
activity = daily.groupby(keys + ["previous_return_pct"], as_index=False)[flags].max()
activity.to_csv(data / "activity_by_market.csv", index=False, float_format="%.6f")

print(activity.groupby("market")[flags].sum())
