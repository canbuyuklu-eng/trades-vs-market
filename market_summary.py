import pandas as pd

market = pd.read_csv("market.csv")
previous_return = market["previous_return_pct"].dropna()

print("Days after a decline:", (previous_return < 0).sum())
print("Days after a rise:", (previous_return > 0).sum())
print("Days after no change:", (previous_return == 0).sum())
