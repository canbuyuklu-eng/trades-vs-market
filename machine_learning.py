"""Run after performance_analysis.py, or use the supplied grouped counts."""
from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent / "results"
entry_groups = pd.read_csv(folder / "entry_groups.csv")

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)

counts = entry_groups["purchases"]
purchases = entry_groups.loc[entry_groups.index.repeat(counts)].copy()
purchases["won"] = (purchases.groupby(level=0).cumcount() < purchases["wins"]).astype(int)
purchases = purchases.reset_index(drop=True)
purchases["us_market"] = (purchases["market"] == "US").astype(int)
features = ["us_market", "repeat", "small_at_purchase"]

assert len(purchases) == counts.sum()
assert purchases["won"].sum() == entry_groups["wins"].sum()
assert (purchases["resolved"] >= purchases["year"]).all()

models = {
    "Historical rate": DummyClassifier(strategy="prior"),
    "Logistic regression": LogisticRegression(C=1, max_iter=1000),
    "Decision tree": DecisionTreeClassifier(max_depth=2, min_samples_leaf=12, random_state=210),
    "Random forest": RandomForestClassifier(
        n_estimators=200, max_depth=3, min_samples_leaf=12, random_state=210
    ),
}

predictions = []
folds = []

for year in [2024, 2025, 2026]:
    train = purchases[purchases["resolved"] < year]
    test = purchases[purchases["year"] == year]
    assert train["year"].max() < year
    assert train["won"].nunique() == 2 and len(test) > 0
    folds.append([year, len(train), len(test), int(test["won"].sum())])

    for name, model in models.items():
        model.fit(train[features], train["won"])
        probability = model.predict_proba(test[features])[:, 1]
        predictions.append(
            pd.DataFrame(
                {
                    "year": year,
                    "model": name,
                    "actual": test["won"].to_numpy(),
                    "probability": probability,
                    "predicted": (probability >= 0.5).astype(int),
                }
            )
        )

predictions = pd.concat(predictions, ignore_index=True)
folds = pd.DataFrame(folds, columns=["Test year", "Training buys", "Test buys", "Beat index"])

scores = []
for name, rows in predictions.groupby("model", sort=False):
    actual = rows["actual"]
    predicted = rows["predicted"]
    scores.append(
        [
            name,
            len(rows),
            brier_score_loss(actual, rows["probability"]),
            accuracy_score(actual, predicted),
            precision_score(actual, predicted, zero_division=0),
            recall_score(actual, predicted, zero_division=0),
            f1_score(actual, predicted, zero_division=0),
        ]
    )

scores = pd.DataFrame(
    scores, columns=["Model", "Buys", "Brier", "Accuracy", "Precision", "Recall", "F1"]
)
predictions["error"] = (predictions["probability"] - predictions["actual"]) ** 2
by_year = predictions.pivot_table(index="model", columns="year", values="error", aggfunc="mean")
by_year = by_year.loc[scores["Model"]]

scores.to_csv(folder / "model_scores.csv", index=False, float_format="%.6f")
by_year.to_csv(folder / "brier_by_year.csv", float_format="%.6f")
print(folds.to_string(index=False))
print(scores.round(4).to_string(index=False))
print(by_year.round(4).to_string())
