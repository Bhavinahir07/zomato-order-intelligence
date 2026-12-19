import sys
from pathlib import Path

import pandas as pd

from mlops.monitoring import LOG_PATH, METRICS

ROOT = Path(__file__).resolve().parent.parent
USED = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
        "rider_load", "weather", "payment_mode", "promo_used"]


def usable_rows(df):
    return df.dropna(subset=USED).reset_index(drop=True)


def row_to_payload(row):
    return {
        "restaurant_id": int(row["restaurant_id"]), "order_ts": str(row["order_ts"]), "city": str(row["city"]),
        "items": int(row["items"]), "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]), "rider_load": float(row["rider_load"]),
        "weather": str(row["weather"]), "payment_mode": str(row["payment_mode"]), "promo_used": int(row["promo_used"]),
    }


def main(n_requests=200):
    from fastapi.testclient import TestClient

    from app.main import app

    if LOG_PATH.exists():
        LOG_PATH.unlink()
    rows = usable_rows(pd.read_csv(ROOT / "data" / "test.csv"))
    with TestClient(app) as client:
        for i in range(n_requests):
            payload = row_to_payload(rows.iloc[i % len(rows)])
            endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            assert client.post(endpoint, json=payload).status_code == 200
    snap = METRICS.snapshot()
    pct = snap["latency_ms"]
    print(f"| Requests | P50 ms | P95 ms | P99 ms |\n|---:|---:|---:|---:|\n| {snap['total_predictions']} | {pct['p50']:.2f} | {pct['p95']:.2f} | {pct['p99']:.2f} |")
    print(f"\nTotal predictions {snap['total_predictions']}, total errors {snap['total_errors']}, "
          f"flagged share of last 100 cancel-risk predictions {snap['flagged_share_last_100']:.2f}")
    print("\nFirst 20 log lines:")
    for line in LOG_PATH.read_text(encoding="utf-8").splitlines()[:20]:
        print(line)


if __name__ == "__main__":
    sys.exit(main())