"""Run collect_market_data.py first, then use python3 performance_analysis.py /path/to/private.csv.

The private stock fills need date, time, market, symbol, side, quantity, total,
asset_type and currency. Total is the gross fill value before fees. Optional
review_group flags corporate actions with unresolved cost basis. Keep the fills CSV
outside the public repository. Only grouped results are exported.

Each sale is one observation, including partial exits. Match the oldest shares
first and invest each matched purchase cost in the local price index over the
same statement dates. Closing levels approximate intraday timing. No dividends,
fees, taxes or automatic split adjustments. Reconcile splits before using a new
statement. Exclude a symbol if its inventory goes negative or is flagged.

For the exploratory size comparison, classify sales using the original purchase
cost of just the shares sold. The cutoff is each market's own median. The weights
are purchase costs in local currency. They are not portfolio weights over time.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    raise SystemExit("Usage: python3 performance_analysis.py /path/to/private.csv")

fills = pd.read_csv(sys.argv[1])
orders = fills.loc[fills["asset_type"] == "STOCK"].copy()
public = pd.read_csv(folder / "MyTradeData.csv")
calendar = pd.read_csv(folder / "data" / "market.csv")
keys = ["market", "date", "symbol", "side"]
required = keys + ["time", "quantity", "total", "currency"]

if orders.empty or orders[required].isna().any().any():
    raise ValueError("Missing stock execution data.")
if public[keys].isna().any().any() or not orders.groupby(keys).size().equals(
    public.groupby(keys).size()
):
    raise ValueError("The private stock orders do not match MyTradeData.csv.")
if not orders["side"].isin(["BUY", "SELL"]).all():
    raise ValueError("Invalid trade direction.")
if not orders["market"].map({"BIST": "TRY", "US": "USD"}).eq(orders["currency"]).all():
    raise ValueError("Unexpected currency or market.")
if (
    not np.isfinite(orders[["quantity", "total"]]).all().all()
    or not (orders[["quantity", "total"]] > 0).all().all()
):
    raise ValueError("Use positive executed quantities and gross amounts.")

orders["units"] = (orders["quantity"] * 1000000).round().astype("int64")
if (orders["units"] <= 0).any() or (
    orders["units"] / 1000000 - orders["quantity"]
).abs().max() > 1e-10:
    raise ValueError("Expected quantities with at most six decimal places.")
orders["timestamp"] = pd.to_datetime(
    orders["date"] + " " + orders["time"], format="%Y-%m-%d %H:%M:%S"
)
if orders.duplicated(["market", "symbol", "timestamp"]).any():
    raise ValueError("Check the order of simultaneous fills.")
orders["review"] = False
if "review_group" in orders:
    orders["review"] = orders["review_group"].notna()

if not np.isfinite(calendar["Close"]).all() or (calendar["Close"] <= 0).any():
    raise ValueError("Invalid closing level.")
dates = ["market", "date"]
orders = orders.merge(calendar[dates + ["Close"]], on=dates, how="left", validate="many_to_one")
status = public[dates + ["date_status"]].drop_duplicates()
orders = orders.merge(status, on=dates, validate="many_to_one")
if not orders["Close"].notna().eq(orders["date_status"].eq("matched")).all():
    raise ValueError("Check the market calendar against the statement dates.")

output = folder / "results"
output.mkdir(exist_ok=True)

results = []
sale_details = []
entry_parts = []

orders = orders.sort_values("timestamp")
if orders[orders["side"].eq("BUY")].duplicated(["market", "timestamp"]).any():
    raise ValueError("Confirm the sequence of same-time purchases before computing prior size.")
orders["buy_id"] = orders.index
buys = orders[orders["side"] == "BUY"].copy()
buys["repeat"] = buys.duplicated(["market", "symbol"]).astype(int)
buys["past_median"] = float("nan")
for venue, group in buys.groupby("market"):
    buys.loc[group.index, "past_median"] = (
        group["total"].astype(float).expanding().median().shift(1)
    )
buys["small_at_purchase"] = (buys["total"] <= buys["past_median"]).astype(int)
buys["year"] = buys["date"].str[:4].astype(int)

for market, trades in orders.groupby("market"):
    sales = []
    inventory_exclusions = 0
    date_exclusions = 0
    open_symbols = 0

    for symbol, group in trades.groupby("symbol"):
        group = group.sort_values("timestamp")
        signed = group["units"].where(group["side"] == "BUY", -group["units"])
        if group["review"].any() or (signed.cumsum() < 0).any():
            inventory_exclusions += int(group["side"].eq("SELL").sum())
        else:
            open_symbols += int(signed.sum() > 0)
            lots = []
            for order in group.itertuples():
                if order.side == "BUY":
                    lots.append(
                        [
                            order.units,
                            order.total / order.units,
                            order.Close,
                            order.date,
                            order.buy_id,
                        ]
                    )
                else:
                    sale_parts = []
                    remaining = order.units
                    cost = 0.0
                    index_value = 0.0
                    valid_dates = pd.notna(order.Close)
                    for lot in lots:
                        used = min(remaining, lot[0])
                        if used > 0:
                            purchase_cost = used * lot[1]
                            cost += purchase_cost
                            if pd.isna(lot[2]):
                                valid_dates = False
                            elif valid_dates:
                                index_value += purchase_cost * order.Close / lot[2]
                            sale_parts.append(
                                [
                                    lot[4],
                                    used,
                                    purchase_cost,
                                    order.total * used / order.units,
                                    purchase_cost * order.Close / lot[2],
                                    lot[3],
                                    order.date,
                                    market,
                                ]
                            )
                            lot[0] -= used
                            remaining -= used

                    if remaining != 0:
                        raise ValueError("Unmatched shares in a sale.")
                    if valid_dates:
                        sales.append([cost, order.total, index_value])
                        sale_details.append(
                            [
                                market,
                                symbol,
                                order.date,
                                cost,
                                order.total,
                                index_value,
                                any(part[5] == order.date for part in sale_parts),
                            ]
                        )
                        entry_parts.extend(sale_parts)
                    else:
                        date_exclusions += 1

    closed = pd.DataFrame(sales, columns=["cost", "proceeds", "index_value"])
    if closed.empty:
        raise ValueError("No eligible sales for " + market)
    stock = 100 * (closed["proceeds"] / closed["cost"] - 1)
    benchmark = 100 * (closed["index_value"] / closed["cost"] - 1)
    excess = stock - benchmark
    capital = closed["cost"].sum()
    ahead = excess > 1e-9
    behind = excess < -1e-9
    smaller = closed["cost"] <= closed["cost"].median()

    row = {
        "market": market,
        "sales": int(trades["side"].eq("SELL").sum()),
        "eligible_sales": len(closed),
        "excluded_inventory": inventory_exclusions,
        "excluded_dates": date_exclusions,
        "open_symbols_in_checked_inventory": open_symbols,
        "wins": int(ahead.sum()),
        "behind": int(behind.sum()),
        "ties": int((~ahead & ~behind).sum()),
        "outperformance_pct": ahead.mean() * 100,
        "mean_stock_pct": stock.mean(),
        "mean_index_pct": benchmark.mean(),
        "mean_excess_pp": excess.mean(),
        "median_excess_pp": excess.median(),
        "cost_weighted_excess_pp": (closed["cost"] * excess).sum() / capital,
        "cost_weighted_stock_pct": 100 * (closed["proceeds"].sum() / capital - 1),
        "cost_weighted_index_pct": 100 * (closed["index_value"].sum() / capital - 1),
        "mean_lead_pp": excess[ahead].mean(),
        "mean_shortfall_pp": -excess[behind].mean(),
    }

    if behind.any() and ahead.any():
        row["lead_to_shortfall_ratio"] = row["mean_lead_pp"] / row["mean_shortfall_pp"]

    for label, mask in [("smaller", smaller), ("larger", ~smaller)]:
        costs = closed.loc[mask, "cost"]
        row[label + "_sales"] = len(costs)
        row[label + "_share_of_cost_pct"] = 100 * costs.sum() / capital
        if len(costs) > 0:
            row[label + "_weighted_excess_pp"] = (costs * excess[mask]).sum() / costs.sum()

    results.append(row)

summary = pd.DataFrame(results)
summary.to_csv(folder / "performance_summary.csv", index=False, float_format="%.4f")
columns = [
    "market",
    "eligible_sales",
    "smaller_weighted_excess_pp",
    "larger_weighted_excess_pp",
    "cost_weighted_excess_pp",
]
print(summary.reindex(columns=columns).round(2).to_string(index=False))


parts = pd.DataFrame(
    entry_parts,
    columns=["buy_id", "sold", "cost", "proceeds", "benchmark", "entry", "exit", "market"],
)
details = pd.DataFrame(
    sale_details,
    columns=["market", "symbol", "exit", "cost", "proceeds", "benchmark", "intraday"],
)
details["weighted_diff"] = 100 * (details["proceeds"] - details["benchmark"])
details["gap"] = details["weighted_diff"] / details["cost"]
details["month"] = details["exit"].str[:7]
details["year"] = details["exit"].str[:4]

details["small_year"] = details["cost"] <= details.groupby(["market", "year"])[
    "cost"
].transform("median")
details["small"] = details["cost"] <= details.groupby("market")["cost"].transform("median")
parts["symbol"] = parts["buy_id"].map(buys.set_index("buy_id")["symbol"])
parts["days"] = (pd.to_datetime(parts["exit"]) - pd.to_datetime(parts["entry"])).dt.days
parts["duration"] = pd.cut(
    parts["days"], [-1, 7, 30, 90, float("inf")], labels=["0-7", "8-30", "31-90", "91+"]
)
parts["weighted_diff"] = 100 * (parts["proceeds"] - parts["benchmark"])
sold = parts.groupby("buy_id").agg(
    sold=("sold", "sum"),
    last_sale=("exit", "max"),
    gain=("weighted_diff", "sum"),
    cost=("cost", "sum"),
)
entries = buys.join(sold, on="buy_id", how="inner")
entries = entries.loc[
    (entries["units"] == entries["sold"]) & entries["past_median"].notna()
].copy()
entries["won"] = (entries["gain"] / entries["cost"] > 1e-9).astype(int)

entries["resolved"] = entries["last_sale"].str[:4].astype(int)
entry_groups = entries.groupby(
    ["market", "year", "resolved", "repeat", "small_at_purchase"], as_index=False
).agg(purchases=("won", "size"), wins=("won", "sum"))
entry_groups.to_csv(output / "entry_groups.csv", index=False)

annual = []
durations = []
sensitivity = []
distribution = []
inference = []
draws = 20000

for venue, group in details.groupby("market"):
    total_cost = group["cost"].sum()
    annual_groups = group.groupby("year")
    for year, subset in annual_groups:
        cost = subset["cost"].sum()
        year_result = [
            venue,
            int(year),
            len(subset),
            100 * cost / total_cost,
            100 * (subset["proceeds"].sum() / cost - 1),
            100 * (subset["benchmark"].sum() / cost - 1),
            subset["weighted_diff"].sum() / cost,
        ]
        for flag in [True, False]:
            segment = subset[subset["small"] == flag]
            result = np.nan
            if not segment.empty:
                result = segment["weighted_diff"].sum() / segment["cost"].sum()
            year_result.extend([len(segment), result])
        annual.append(year_result)
    market_parts = parts[parts["market"] == venue]
    for label, subset in market_parts.groupby("duration", observed=True):
        cost = subset["cost"].sum()
        tickers = subset.groupby("symbol")[["weighted_diff", "cost"]].sum()
        difference = subset["weighted_diff"].sum()
        reduced = (difference - tickers["weighted_diff"]) / (cost - tickers["cost"]).where(
            cost - tickers["cost"] > 1e-8
        )
        durations.append(
            [
                venue,
                label,
                len(subset),
                100 * cost / total_cost,
                difference / cost,
                len(tickers),
                reduced.min(),
                reduced.max(),
            ]
        )

    for percentile in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]:
        distribution.append([venue, 100 * percentile, group["gap"].quantile(percentile)])

    best = group["gap"].idxmax()
    for scenario, subset, cut in [
        ("All eligible sales", group, "small"),
        ("Within-year median", group, "small_year"),
        ("Omit best sale", group.drop(best), "small"),
        ("No same-day lots", group[~group["intraday"]], "small"),
    ]:
        row = [
            venue,
            scenario,
            len(subset),
            subset["weighted_diff"].sum() / subset["cost"].sum(),
        ]
        for small in [True, False]:
            segment = subset[subset[cut] == small]
            row.extend([len(segment), segment["weighted_diff"].sum() / segment["cost"].sum()])
        sensitivity.append(row)

    for unit in ["symbol", "month"]:
        blocks = group.groupby(unit)
        totals = blocks[["cost", "weighted_diff"]].sum()
        small_totals = group[group["small"]].groupby(unit)[["cost", "weighted_diff"]].sum()
        small_totals = small_totals.reindex(totals.index, fill_value=0)
        large_totals = totals - small_totals
        count = len(totals)
        rng = np.random.default_rng(210)
        weights = rng.multinomial(count, np.full(count, 1 / count), size=draws)
        differences = totals["weighted_diff"].to_numpy()
        costs = totals["cost"].to_numpy()
        estimated = differences.sum() / costs.sum()
        bootstrap = (weights @ differences) / (weights @ costs)
        low, high = np.quantile(bootstrap, [0.025, 0.975])

        signs = rng.choice([-1, 1], size=(draws, count))
        extreme = np.abs(signs @ differences) >= abs(differences.sum()) - 1e-9
        p_value = (1 + extreme.sum()) / (draws + 1)
        inference.append(
            [venue, unit, count, "All sales", estimated, low, high, p_value, draws]
        )

        small_draws = weights @ small_totals.to_numpy()
        large_draws = weights @ large_totals.to_numpy()
        valid = (small_draws[:, 0] > 1e-8) & (large_draws[:, 0] > 1e-8)
        spread = (
            small_draws[valid, 1] / small_draws[valid, 0]
            - large_draws[valid, 1] / large_draws[valid, 0]
        )
        low, high = np.quantile(spread, [0.025, 0.975])
        gap = (
            small_totals["weighted_diff"].sum() / small_totals["cost"].sum()
            - large_totals["weighted_diff"].sum() / large_totals["cost"].sum()
        )
        inference.append(
            [
                venue,
                unit,
                count,
                "Smaller minus larger",
                gap,
                low,
                high,
                np.nan,
                int(valid.sum()),
            ]
        )

exports = [
    (
        "annual",
        annual,
        [
            "market",
            "year",
            "sales",
            "cost_share_pct",
            "stock_pct",
            "index_pct",
            "gap_pp",
            "smaller_n",
            "smaller_pp",
            "larger_n",
            "larger_pp",
        ],
    ),
    (
        "holding",
        durations,
        [
            "market",
            "days",
            "lot_pairs",
            "cost_share_pct",
            "gap_pp",
            "symbols",
            "omit_one_min_pp",
            "omit_one_max_pp",
        ],
    ),
    ("distribution", distribution, ["market", "percentile", "gap_pp"]),
    (
        "sensitivity",
        sensitivity,
        [
            "market",
            "scenario",
            "sales",
            "gap_pp",
            "smaller_n",
            "smaller_pp",
            "larger_n",
            "larger_pp",
        ],
    ),
    (
        "inference",
        inference,
        [
            "market",
            "cluster",
            "clusters",
            "comparison",
            "estimate_pp",
            "low_pp",
            "high_pp",
            "p_two_sided",
            "draws",
        ],
    ),
]
for name, rows, columns in exports:
    pd.DataFrame(rows, columns=columns).to_csv(
        output / (name + ".csv"), index=False, float_format="%.6f"
    )
