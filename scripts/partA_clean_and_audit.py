import pandas as pd

from src.cleaning import clean_orders, check_cleaned, log_to_markdown

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

log = []
clean = clean_orders(raw, log)
check_cleaned(clean)

print(pd.DataFrame(log).to_string(index=False))
print("Cleaned row count:", len(clean))

with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("# Part A - Data audit\n\n")
    f.write("## Cleaning step log\n\n")
    f.write(log_to_markdown(log) + "\n")