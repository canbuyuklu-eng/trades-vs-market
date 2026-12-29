# My Trading Performance vs. the Market

**Mehmet Can Büyüklü** · Sabancı University  
DSA 210 · Introduction to Data Science · Fall 2026–27

## Research question

**How does my trading performance compare to the BIST 100 and S&P 500 indices?**

A stock can earn a positive return and still underperform the market. If I gain 8% on a trade while the index gains 11% over the same period, I finish 3 percentage points behind. I want to know how often I beat the market, by how much, and whether the result depends on when I buy.

I compare my Turkish stocks with the BIST 100 in Turkish lira and my US stocks with the S&P 500 in US dollars. I keep the two markets separate so that exchange rate movements do not affect the comparison.

## Data

My [trading history](MyTradeData.csv) comes from a Midas statement covering **24 February 2023 to 28 December 2026**.

| Market | Benchmark | Buy orders | Sell orders | Total orders |
|---|---|---:|---:|---:|
| Borsa Istanbul | [BIST 100](https://finance.yahoo.com/quote/XU100.IS/history/) | 303 | 267 | 570 |
| United States | [S&P 500](https://finance.yahoo.com/quote/%5EGSPC/history/) | 101 | 81 | 182 |
| **Total** | | **404** | **348** | **752** |

The public file contains order dates, tickers, trade directions and the previous session’s index return. I keep execution prices, quantities and account details private. The 752 orders include both purchases and sales, and a single position can involve several orders.

## Measuring performance

**The return comparison is in progress.** I will use my private execution records to match each sale to the earliest unsold shares of the same stock. I will account for partial sales and stock splits, then compare each closed trade with its benchmark over the same dates.

| Measure | What it tells me |
|---|---|
| Excess return | The stock’s percentage return minus the index’s percentage return over the holding period |
| Outperformance rate | The share of closed trades with a positive excess return |
| Amount-weighted excess return | The average excess return when larger investments carry more weight |

I will use index closing levels on the purchase and sale dates. This approximates the timing of intraday trades. The comparison covers price changes before fees, taxes and dividends. I will report open positions and records with uncertain execution dates separately.

To explore the role of timing, I will compare excess returns on purchases made after market declines with those made after rises. I will also check whether the pattern changes with the length of time I hold a stock.

## First findings on trading behavior

I bought US stocks slightly more often after a decline. My buying frequency in Türkiye barely changed. In both markets, I sold more often after a decline.

| Market | Action | After a decline | After a rise | Difference |
|---|---|---:|---:|---:|
| BIST | Buy | 64/468 · 13.68% | 69/495 · 13.94% | −0.26 pp |
| BIST | Sell | 65/468 · 13.89% | 59/495 · 11.92% | +1.97 pp |
| US | Buy | 32/430 · 7.44% | 34/534 · 6.37% | +1.07 pp |
| US | Sell | 16/430 · 3.72% | 17/534 · 3.18% | +0.54 pp |

The difference is the rate after a decline minus the rate after a rise, in percentage points (pp). For example, I bought US stocks in 32 of the 430 sessions that followed an S&P 500 decline. Three purchases in one session count as one buy day. The denominator includes every session in the group, even when I made no trades.

**Date check.** The statement lists 29 orders on weekends or market holidays. I grouped orders by the last open session before the recorded date. For example, a Saturday order and a Monday order share Friday’s return when Friday was the last trading day. Excluding the 29 flagged records changes the buy-rate difference to −0.06 points in Türkiye and +1.45 points in the US.

These frequencies describe when I traded. Whether those trades beat the index remains an open question.

## Reproduce the trading behavior results

The calculation below uses the public CSV and daily index prices from Yahoo Finance. It covers both markets for the full statement period. The [standalone collection script](collect_market_data.py) currently covers BIST from December 2024 onward.

From the repository folder, install the [dependencies](requirements.txt). I tested the calculation with Python 3.12.

```bash
python3 -m pip install -r requirements.txt
```

<details>
<summary><strong>Show the Python calculation for both markets</strong></summary>

Run this in a Python session or notebook with `MyTradeData.csv` in the working directory. The index data supplies the sessions with no trades, which are absent from the order file.

```python
import pandas as pd
import yfinance as yf

orders = pd.read_csv("MyTradeData.csv", parse_dates=["previous_session"])
benchmarks = {"BIST": "XU100.IS", "US": "^GSPC"}
bist_closes = {"2023-12-25": 7264.87, "2024-12-25": 9916.22, "2025-12-25": 11336.18}

for market, ticker in benchmarks.items():
    history = yf.Ticker(ticker).history(start="2023-02-15", end="2026-12-29", auto_adjust=False)
    close = history["Close"].dropna().copy()
    close.index = close.index.tz_localize(None).normalize()
    if market == "BIST":
        for day, value in bist_closes.items():
            if pd.Timestamp(day) not in close.index:
                close.loc[pd.Timestamp(day)] = value

    close = close.sort_index()
    sessions = pd.DataFrame(index=close.index)
    sessions["previous_session"] = close.index.to_series().shift(1)
    sessions["move"] = close.pct_change(fill_method=None).shift(1)
    sessions = sessions.loc["2023-02-24":"2026-12-28"].copy()
    assert len(sessions) == {"BIST": 963, "US": 964}[market], "Check index coverage"

    trades = orders[orders["market"] == market]
    assert trades["previous_session"].isin(sessions["previous_session"]).all()
    for side in ["BUY", "SELL"]:
        dates = trades.loc[trades["side"] == side, "previous_session"]
        sessions[side] = sessions["previous_session"].isin(dates)

    print(market)
    for label, group in [("Down", sessions[sessions["move"] < 0]),
                         ("Up", sessions[sessions["move"] > 0])]:
        print(label, len(group), "sessions")
        print((group[["BUY", "SELL"]].mean() * 100).round(2))
```

To repeat the date check, add `orders = orders[orders["date_status"] == "matched"]` before the loop. Keep both market calendars unchanged.

I used Yahoo Finance via `yfinance`. Three missing BIST closing levels came from Anadolu Agency reports for 25 December in [2023](https://www.aa.com.tr/tr/ekonomi/borsa-gunu-dususle-tamamladi/3092192), [2024](https://f.aa.com.tr/tr/ekonomi/borsa-gunu-yukselisle-tamamladi/3434261) and [2025](https://www.aa.com.tr/tr/ekonomi/borsa-gunu-yatay-seyirle-tamamladi/3781001). The code uses each value only if the corresponding close is missing.

</details>

## Next steps

- Complete the return comparison and report how many closed trades qualify in each market.
- Test whether the differences in buying and selling frequency persist across years.
- Train a model on data through 2025 to predict buy days in 2026 and compare it with a baseline that always predicts the historical buy rate.
