from pathlib import Path
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

orders = pd.read_csv(DATA_DIR / "olist_orders_features.csv")
reviews = pd.read_csv(DATA_DIR / "order_review_features.csv")
analysis = orders.merge(reviews, on="order_id", how="inner")
analysis = analysis.dropna(subset=["delivery_delay_days", "review_score"])

late = analysis.loc[analysis["delivery_delay_days"] > 0, "review_score"]
on_time = analysis.loc[analysis["delivery_delay_days"] <= 0, "review_score"]

print("Late orders:", len(late), "| On-time/early orders:", len(on_time))
print("Mean review - late:", late.mean())
print("Mean review - on time/early:", on_time.mean())

test = stats.ttest_ind(late, on_time, equal_var=False, nan_policy="omit")
print("\nWelch's t-test:")
print(test)

# OLS is used here as a baseline association model, not causal proof.
model_data = analysis[["review_score", "delivery_delay_days"]].dropna()
X = sm.add_constant(model_data[["delivery_delay_days"]])
y = model_data["review_score"]
model = sm.OLS(y, X).fit()
print("\nOLS regression:")
print(model.summary())
