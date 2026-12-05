import pandas as pd
import numpy as np

REPORT = "reports/partA_data_audit.md"
MARKER = "<!-- ANALYSIS -->"

train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Task 5: merge with restaurants and customers
merged = train.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
assert (merged["_merge_restaurant"] != "left_only").all(), "an order has no restaurant"

customers = customers.drop(columns=["city"])
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_customer"] != "left_only").all(), "an order has no customer"
assert len(merged) == len(train), "the merge changed the number of rows"
print("Merged rows:", len(merged), "| columns:", merged.shape[1])

table_a = (
    merged.groupby(["city", "weather"])
    .agg(
        mean_delivery_min=("delivery_time_min", "mean"),
        orders=("order_id", "count"),
        cancel_rate=("cancelled", "mean"),
    )
    .reset_index()
)
print(table_a.round(3).to_string(index=False))

merged["over_60"] = merged["delivery_time_min"] > 60
table_b = (merged.groupby("city")["over_60"].mean() * 100).reset_index(name="pct_over_60_min")
print(table_b.round(2).to_string(index=False))


# Task 6: NumPy version, no loops over rows
delivery = merged["delivery_time_min"].to_numpy()
city_arr = merged["city"].to_numpy()
weather_arr = merged["weather"].to_numpy()

cities = np.unique(city_arr)
weathers = np.array(["clear", "rain", "heavy_rain"])

city_mask = city_arr[:, None] == cities[None, :]
weather_mask = weather_arr[:, None] == weathers[None, :]

over = delivery > 60
pct_numpy = (city_mask * over[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100

combo = city_mask[:, :, None] & weather_mask[:, None, :]
sums = (combo * delivery[:, None, None]).sum(axis=0)
counts = combo.sum(axis=0)
matrix_numpy = sums / counts

pct_pandas = table_b["pct_over_60_min"].to_numpy()
matrix_pandas = table_a.pivot(index="city", columns="weather", values="mean_delivery_min").loc[cities, weathers].to_numpy()

diff_pct = np.abs(pct_numpy - pct_pandas).max()
diff_matrix = np.abs(matrix_numpy - matrix_pandas).max()
print("Max abs difference, percentage per city:", diff_pct)
print("Max abs difference, 5x3 matrix:", diff_matrix)
assert diff_pct < 1e-6 and diff_matrix < 1e-6, "NumPy and pandas disagree"

matrix_df = pd.DataFrame(matrix_numpy, index=cities, columns=weathers)

sections = []
sections.append(
    "## Delivery time and cancellation by city and weather (training set)\n\n"
    + table_a.round(3).to_markdown(index=False)
)
sections.append(
    "## Share of orders with delivery time above 60 minutes, by city (training set)\n\n"
    + table_b.round(2).to_markdown(index=False)
)


sections.append(
    "## NumPy check: mean delivery time by city (rows) and weather (columns)\n\n"
    + matrix_df.round(3).to_markdown()
    + f"\n\nMaximum absolute difference to the pandas results: {max(diff_pct, diff_matrix):.2e}"
)


# Write the report: keep the audit part, replace everything after the marker
with open(REPORT, encoding="utf-8") as f:
    base = f.read().split(MARKER)[0]
with open(REPORT, "w", encoding="utf-8") as f:
    f.write(base.rstrip() + "\n\n" + MARKER + "\n\n" + "\n\n".join(sections) + "\n")