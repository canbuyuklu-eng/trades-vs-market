"""My trades vs. the market | DSA 210

Run python3 hypothesis_test.py to report H1 and recalculate H2-H5 from
the grouped counts. This run requires only pandas and the two input CSVs.

To rebuild all tests locally, run collect_market_data.py and then
python3 hypothesis_test.py /path/to/private_fills.csv in the full project.
That command runs performance_analysis.py and refreshes the grouped data.

Each test compares returns with the local index over matching dates.
A gap is the stock return minus the index return, in percentage points.
All tests are two-sided. H1 through H5 identify the five questions.
H0 and Ha denote the null and alternative for each question.
"""

from pathlib import Path
from math import comb
import runpy
import sys

import pandas as pd

root = Path(__file__).resolve().parent
output = root / "results"
output.mkdir(exist_ok=True)
counts_file = output / "paired_counts.csv"

if len(sys.argv) > 2:
    raise SystemExit("Run without arguments or supply one private fills CSV.")

if len(sys.argv) == 2:
    analysis = runpy.run_path(str(root / "performance_analysis.py"))
    sales = analysis["details"].copy()
    portions = analysis["parts"].copy()
    purchases = analysis["buys"].set_index("buy_id")
    calendar = analysis["calendar"][["market", "date", "previous_return_pct"]]
    portions["repeat"] = portions["buy_id"].map(purchases["repeat"])
    portions = portions.merge(
        calendar.rename(columns={"date": "entry"}),
        on=["market", "entry"],
        how="left",
        validate="many_to_one",
    )
    if portions[["repeat", "previous_return_pct", "days"]].isna().any().any():
        raise ValueError("Check entry dates, holding periods and purchase history.")

    sales["H2"] = sales["small"]
    portions["H3"] = portions["previous_return_pct"] < 0
    portions["H4"] = portions["days"].between(8, 30)
    portions["H5"] = portions["repeat"] == 1
    comparisons = [
        ("H2", sales, "Smaller", "Larger"),
        ("H3", portions[portions["previous_return_pct"] != 0], "After a fall", "After a rise"),
        ("H4", portions, "8 to 30 days", "Other durations"),
        ("H5", portions, "Repeat purchase", "First observed purchase"),
    ]
    rows = []
    for test, data, group_a, group_b in comparisons:
        for market, sample in data.groupby("market"):
            totals = sample.groupby(["symbol", test])[["weighted_diff", "cost"]].sum()
            gaps = (totals["weighted_diff"] / totals["cost"]).unstack(test)
            paired = gaps.reindex(columns=[True, False]).dropna()
            if paired.empty:
                raise ValueError("No paired stocks for " + market + " " + test)
            differences = paired[True] - paired[False]
            ahead = (differences > 1e-9).sum()
            behind = (differences < -1e-9).sum()
            rows.append(
                {
                    "test": test,
                    "market": market,
                    "group_a": group_a,
                    "group_b": group_b,
                    "stocks_seen": len(gaps),
                    "paired": len(paired),
                    "ahead": ahead,
                    "behind": behind,
                    "ties": len(paired) - ahead - behind,
                    "median_diff_pp": differences.median(),
                }
            )
    pd.DataFrame(rows).to_csv(counts_file, index=False, float_format="%.6f")

primary = pd.read_csv(output / "inference.csv")
primary = primary[(primary["cluster"] == "symbol") & (primary["comparison"] == "All sales")]
if sorted(primary["market"]) != ["BIST", "US"]:
    raise ValueError("H1 needs one stock-level result for each market.")
if not primary["p_two_sided"].between(0, 1).all():
    raise ValueError("Invalid H1 p-value.")

print("H1 | Did my realized returns differ from the local index?")
print("H0: The cost-weighted gap is zero. Ha: The gap differs from zero.")
print("Stock-level sign-flip test and 95% bootstrap intervals from performance_analysis.py.")
for row in primary.itertuples():
    decision = "Reject H0" if row.p_two_sided <= 0.05 else "Fail to reject H0"
    print(row.market, "|", row.clusters, "stocks | Gap", round(row.estimate_pp, 2),
          "pp | 95% CI", round(row.low_pp, 2), "to", round(row.high_pp, 2),
          "pp | p =", round(row.p_two_sided, 4), "|", decision)

questions = {
    "H2": "Did relative performance vary by trade size?",
    "H3": "Did relative performance vary with the index direction before entry?",
    "H4": "Did holding for 8-30 days differ from other holding periods?",
    "H5": "Did repeat purchases differ from the first observed purchase?"
}

results = pd.read_csv(counts_file)
expected = {(test, market) for test in questions for market in ["BIST", "US"]}
if len(results) != 8 or set(zip(results["test"], results["market"])) != expected:
    raise ValueError("Expected both markets for each of H2-H5.")
numbers = results[["paired", "ahead", "behind", "ties", "stocks_seen"]]
if not ((numbers >= 0) & (numbers % 1 == 0)).all().all():
    raise ValueError("Stock counts must be nonnegative integers.")
if not (results["paired"] == results["ahead"] + results["behind"] + results["ties"]).all():
    raise ValueError("Check paired stock counts.")
if (results["stocks_seen"] < results["paired"]).any():
    raise ValueError("Paired count exceeds available stocks.")

probabilities = []
for row in results.itertuples():
    votes = int(row.ahead + row.behind)
    if votes == 0:
        raise ValueError("No non-tied pairs for " + row.test + " " + row.market)
    smaller_side = int(min(row.ahead, row.behind))
    tail = sum(comb(votes, k) for k in range(smaller_side + 1))
    probabilities.append(min(1.0, 2 * tail / (2**votes)))

results["p_raw"] = probabilities
ordered = results["p_raw"].sort_values()
adjusted = ordered * list(range(len(ordered), 0, -1))
results["p_holm"] = adjusted.cummax().clip(upper=1)
results["reject_at_5pct"] = results["p_holm"] <= 0.05
results.to_csv(output / "hypothesis_results.csv", index=False, float_format="%.9f")

print("\nExploratory comparisons | Two-sided exact sign tests")
print("Only stocks in both groups count. Each stock has one vote. Ties are excluded.")
print("Holm adjustment covers four questions in two markets. Significance level: 5%.")
for test, question in questions.items():
    section = results[results["test"] == test]
    print("\n" + test, "|", question)
    print("Group A:", section.iloc[0]["group_a"], "| Group B:", section.iloc[0]["group_b"])
    print("H0: Among non-tied stocks, A beats B with probability 0.5.")
    print("Ha: This probability differs from 0.5.")
    for row in section.itertuples():
        decision = "Reject H0" if row.reject_at_5pct else "Fail to reject H0"
        print(row.market, "| A ahead", row.ahead, "of", row.ahead + row.behind,
              "| Ties", row.ties, "| p =", round(row.p_raw, 4),
              "| Holm p =", round(row.p_holm, 4), "|", decision)
