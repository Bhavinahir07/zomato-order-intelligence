import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "predictions.jsonl"


class Metrics:
    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_flags = deque(maxlen=100)
        self.latencies_ms = []

    def record(self, latency_ms, flagged=None, error=False):
        self.total_predictions += 1
        if error:
            self.total_errors += 1
        if flagged is not None:
            self.recent_flags.append(1 if flagged else 0)
        self.latencies_ms.append(float(latency_ms))

    def flagged_share(self):
        if not self.recent_flags:
            return 0.0
        return sum(self.recent_flags) / len(self.recent_flags)

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}

    def snapshot(self):
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "flagged_share_last_100": self.flagged_share(),
            "latency_ms": self.latency_percentiles(),
        }


METRICS = Metrics()


def log_prediction(model_version, endpoint, prediction, confidence, latency_ms, log_path=LOG_PATH):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 3),
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record