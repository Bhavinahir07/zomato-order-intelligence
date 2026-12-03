# Zomato Order Intelligence Platform

Capstone project for the AIML course (IIT Patna). It builds a delivery-time model, a cancellation-risk model, customer analytics, a support assistant and a served API on synthetic Zomato-style data.

## How to reproduce

Run from the repository root. More commands will be added as each Part is finished.

Part A: python scripts/partA_clean_and_audit.py (prints the cleaned row count)

## Data files

### orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text, in two formats |
| city | city name with inconsistent case, spaces and the spelling "Bangalore" |
| items | number of items in the order |
| order_value_inr | basket value in rupees, some rows stored as text like "INR 1,240" |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text "NA" |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0 or 1 |
| delivery_time_min | target for the ETA model |
| cancelled | 0 or 1, target for the cancellation model |
| refund_issued | 0 or 1, recorded after the order outcome |

### Other files

- restaurants.csv: restaurant_id, cuisine, rating, avg_prep_min, price_tier
- customers.csv: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share
- interactions.csv: user_id, restaurant_id, rating (a separate rating panel)
- tickets.csv: ticket_id, text, category
- help_center.json: 18 policy documents
- golden_set.json: 16 questions with the expected document
- anomaly_truth.csv: order_id of the 120 injected abnormal orders