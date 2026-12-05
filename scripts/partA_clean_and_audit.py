import pandas as pd

from src.cleaning import (
    add_log,
    check_cleaned,
    clean_orders,
    flag_outliers,
    impute_train_test,
    log_to_markdown,
    split_train_test,
)

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

log = []
clean = clean_orders(raw, log)
check_cleaned(clean)

train, test = split_train_test(clean)
train, test, low, high = flag_outliers(train, test)
add_log(log, "5. train set after split and outlier flag", train)
add_log(log, "5. test set after split and outlier flag", test)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

train_imp, test_imp, fill_values = impute_train_test(train, test)
add_log(log, "6. train set after imputation", train_imp)
add_log(log, "6. test set after imputation", test_imp)

train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)

print(pd.DataFrame(log).to_string(index=False))
print("Cleaned row count:", len(clean))
print("Train rows:", len(train), "| Test rows:", len(test))
print("Cancel rate train:", round(train["cancelled"].mean(), 4), "| test:", round(test["cancelled"].mean(), 4))
print("Outlier fences:", round(low, 2), "to", round(high, 2))
print("Outliers flagged train:", int(train["is_value_outlier"].sum()), "| test:", int(test["is_value_outlier"].sum()))

with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("# Part A - Data audit\n\n")
    f.write("## Cleaning step log\n\n")
    f.write(log_to_markdown(log) + "\n\n")
    f.write("## Outlier flag (IQR rule, fences learned from the training set only)\n\n")
    f.write(f"Fences for order_value_inr: {low:.2f} to {high:.2f}. Flagged rows are kept.\n\n")
    f.write("| Set | Rows | Flagged outliers |\n|---|---|---|\n")
    f.write(f"| train | {len(train)} | {int(train['is_value_outlier'].sum())} |\n")
    f.write(f"| test | {len(test)} | {int(test['is_value_outlier'].sum())} |\n\n")
    f.write("## Imputation values (learned from the training set only)\n\n")
    f.write("| Column | Fill value |\n|---|---|\n")
    for col, value in fill_values.items():
        f.write(f"| {col} | {value} |\n")