# MyTradesVsMarket

DSA 210 Introduction to Data Science term project, Sabancı University, Fall 2026-27
Mehmet Can Büyüklü

## Research question

Do my own stock trades do better than putting the same money into the BIST 100 index on the same days? If they do not, which of my trading habits explain the difference?

## Data

| Dataset | Source | Status |
|---|---|---|
| BIST 100 daily closes | Yahoo Finance, collected with `yfinance` | Planned |
| My trade history | Export from my brokerage account | Planned |
| Daily prices of the stocks I traded | Yahoo Finance, collected with `yfinance` | Planned |

Raw brokerage files and money amounts will not be published. Results will be shared as percentages.

### `data/market.csv`

This file is not in the repository yet. Running `collect_market_data.py` creates it.

| Column | Meaning |
|---|---|
| `date` | Trading day |
| `Close` | Closing value of the BIST 100 |
| `return_pct` | Return from the previous close to this close, in percent |
| `previous_return_pct` | `return_pct` of the previous trading day |

The first rows have empty return values because there is no earlier day to compare with. The BIST 100 is a price index, so dividends are not included.

## Plan

1. Collect the index data, my trades and the stock prices
2. Clean the data and calculate the excess return of each trade over the index
3. Exploratory data analysis
4. Hypothesis tests
5. Machine learning models
6. Results and limitations

## How to run

```
pip install -r requirements.txt
python collect_market_data.py
```
