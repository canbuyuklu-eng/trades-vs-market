from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
trade_file = folder / "trades.csv"
if not trade_file.exists():
    trade_file = folder / "DSA210_100.csv"

trades = pd.read_csv(trade_file, usecols=["date", "market", "side", "asset_type"])
stocks = trades[trades["asset_type"] == "STOCK"].copy()
stocks["date"] = pd.to_datetime(stocks["date"], format="%Y-%m-%d")

if stocks.empty or stocks["date"].isna().any():
    raise ValueError("Check the stock orders and their dates.")
if not stocks["market"].isin(["BIST", "US"]).all() or not stocks["side"].isin(["BUY", "SELL"]).all():
    raise ValueError("Check the market and side columns.")

stocks["buy"] = (stocks["side"] == "BUY").astype(int)
stocks["sell"] = (stocks["side"] == "SELL").astype(int)

for market in ["BIST", "US"]:
    market_trades = stocks[stocks["market"] == market]
    daily = market_trades.groupby("date")[["buy", "sell"]].max()
    daily.to_csv(folder / ("daily_" + market.lower() + ".csv"))
    print(market, len(market_trades), "stock orders on", len(daily), "statement dates")
