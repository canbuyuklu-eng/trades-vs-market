from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
data = folder / "data"
market = pd.read_csv(data / "market.csv")
activity = pd.read_csv(data / "activity_by_market.csv")

keys = ["market", "previous_session"]
flags = ["buy_all", "sell_all", "buy_matched", "sell_matched"]

if market.empty or activity.empty or market.isna().any().any() or activity.isna().any().any():
    raise ValueError("Check both input files for missing data.")
if not activity[flags].isin([0, 1]).all().all():
    raise ValueError("Trade indicators must be 0 or 1.")

sessions = market.merge(
    activity, on=keys, how="outer",
    validate="one_to_one", suffixes=("", "_trade")
)

if sessions["date"].isna().any():
    raise ValueError("A trading record is missing from the market calendar.")

difference = sessions["previous_return_pct"] - sessions["previous_return_pct_trade"]
if (difference.abs() > 0.000001).any():
    raise ValueError("Index returns do not match the trading data.")

sessions = sessions.drop(columns="previous_return_pct_trade")
sessions[flags] = sessions[flags].fillna(0).astype(int)
sessions = sessions.sort_values(["market", "date"])

sessions["direction"] = "Flat"
sessions.loc[sessions["previous_return_pct"] < 0, "direction"] = "Down"
sessions.loc[sessions["previous_return_pct"] > 0, "direction"] = "Up"
sessions.to_csv(data / "sessions.csv", index=False)

results = []

for sample, label in [("all", "All records"), ("matched", "Matched only")]:
    summary = sessions.groupby(["market", "direction"], as_index=False).agg(
        days=("date", "size"),
        buy_days=("buy_" + sample, "sum"),
        sell_days=("sell_" + sample, "sum")
    )
    summary.insert(1, "sample", label)
    summary["buy_pct"] = (100 * summary["buy_days"] / summary["days"]).round(2)
    summary["sell_pct"] = (100 * summary["sell_days"] / summary["days"]).round(2)
    results.append(summary)

rates = pd.concat(results, ignore_index=True)
rates.to_csv(folder / "trading_rates.csv", index=False)
print(rates.to_string(index=False))
