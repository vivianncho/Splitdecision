"""Generate a SYNTHETIC example dataset so the app has something to show.
Replace with a real export (user_id, variant, converted, revenue, pre_revenue)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 8000
variant = rng.choice(["A", "B"], size=n)
pre = rng.gamma(2.0, 10.0, size=n)
base = np.where(variant == "B", 0.115, 0.10)
converted = rng.random(n) < base
revenue = converted * (0.6 * pre + rng.normal(20, 5, n)).clip(0)
pd.DataFrame({"user_id": range(n), "variant": variant, "converted": converted.astype(int),
              "revenue": revenue.round(2), "pre_revenue": pre.round(2)}).to_csv(
    "sample_data/synthetic_checkout_test.csv", index=False)
print("wrote sample_data/synthetic_checkout_test.csv")
