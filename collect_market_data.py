from pathlib import Path
import pandas as pd
import yfinance as yf

folder = Path(__file__).resolve().parent
data = folder / "data"
data.mkdir(exist_ok=True)

benchmarks = {"BIST": "XU100.IS", "US": "^GSPC"}
expected_sessions = {"BIST": 963, "US": 964}

bist_fallback = {
    "2023-12-25": 7264.87,
    "2024-12-25": 9916.22,
    "2025-12-25": 11336.18
}

tables = []

for market, ticker in benchmarks.items():
    prices = yf.Ticker(ticker).history(
        start="2023-02-15",
        end="2026-12-29",
        auto_adjust=False
    )

    if prices.empty:
        raise ValueError("No prices for " + market)

    close = prices["Close"].dropna().copy()
    close.index = close.index.tz_localize(None).normalize()

    if market == "BIST":
        for day, value in bist_fallback.items():
            if pd.Timestamp(day) not in close.index:
                close.loc[pd.Timestamp(day)] = value

    close = close.sort_index()

    if not close.index.is_unique or (close <= 0).any():
        raise ValueError("Invalid market data for " + market)

    daily = close.to_frame("Close")
    daily.index.name = "date"
    daily["market"] = market
    daily["previous_session"] = daily.index.to_series().shift(1)
    daily["return_pct"] = close.pct_change(fill_method=None) * 100
    daily["previous_return_pct"] = daily["return_pct"].shift(1)

    daily = daily.loc["2023-02-24":"2026-12-28"].copy()

    if len(daily) != expected_sessions[market] or daily.isna().any().any():
        raise ValueError("Unexpected session coverage for " + market)

    tables.append(daily.reset_index())

    print(market, len(daily), "sessions")

pd.concat(tables, ignore_index=True).to_csv(
    data / "market.csv", index=False
)
