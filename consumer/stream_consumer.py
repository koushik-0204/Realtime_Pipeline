"""
Phase 2: Stream Consumer with Rolling Window Aggregations
---------------------------------------------------------
Reads events from the shared bus and computes time-window features.

KEY CONCEPT — Why rolling windows?
  A single transaction tells you almost nothing. But knowing that a user
  made 15 transactions in the last 10 minutes with an average of $8 each
  is a strong fraud signal. These aggregated values ARE the features.

  Rolling window = only look at events within [now - window_size, now].
  As new events arrive, old ones fall out of the window automatically.

Window sizes used here:
  - 5 minutes:  catches rapid card-testing bursts
  - 10 minutes: broader pattern detection

In production, frameworks like Apache Flink or Spark Structured Streaming
handle windowing at massive scale. Here we implement it manually so you
understand what those frameworks do under the hood.
"""

import time
import threading
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, Any

# Import the shared bus from Phase 1
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from producer.event_producer import event_bus


# ---------------------------------------------------------------------------
# Per-user event windows
# Each user gets a deque of their recent events (auto-sorted by arrival time)
# ---------------------------------------------------------------------------
user_windows: Dict[str, deque] = defaultdict(lambda: deque(maxlen=500))


def compute_features(user_id: str, window_minutes_list: list = [5, 10]) -> dict:
    """
    Computes rolling-window features for a given user at the current moment.

    Returns a flat dict of feature_name -> value, ready for the model.

    Why flat dict? Feature stores and ONNX models both expect a flat
    key-value structure, not nested objects.
    """
    now = datetime.utcnow()
    events = list(user_windows[user_id])

    features = {"user_id": user_id, "computed_at": now.isoformat()}

    for w in window_minutes_list:
        cutoff = now - timedelta(minutes=w)
        # Filter events within this window
        window_events = [
            e for e in events
            if datetime.fromisoformat(e["timestamp"]) >= cutoff
        ]

        amounts = [e["amount"] for e in window_events]

        features[f"tx_count_{w}min"]   = len(window_events)
        features[f"tx_amount_sum_{w}min"] = round(sum(amounts), 2) if amounts else 0.0
        features[f"tx_amount_avg_{w}min"] = round(sum(amounts)/len(amounts), 2) if amounts else 0.0
        features[f"tx_amount_max_{w}min"] = round(max(amounts), 2) if amounts else 0.0

        # Unique merchant categories in window (diversity = less suspicious)
        cats = {e["merchant_category"] for e in window_events}
        features[f"unique_merchants_{w}min"] = len(cats)

    # Velocity ratio: are short-window counts unusually high vs long-window?
    # High ratio = sudden burst = fraud signal
    ratio = (
        features["tx_count_5min"] / features["tx_count_10min"]
        if features["tx_count_10min"] > 0 else 0.0
    )
    features["velocity_ratio_5_10"] = round(ratio, 4)

    return features


class StreamConsumer:
    """
    Polls the event bus and maintains per-user rolling windows.
    Also accumulates a labeled dataset for offline training (Phase 3).
    """

    def __init__(self, poll_interval: float = 0.1):
        self.poll_interval = poll_interval   # seconds between polls
        self._running = False
        self._thread = None
        self.processed_count = 0
        self.training_data = []   # (features_dict, label) pairs for offline store

    def _process_event(self, event: dict):
        """Adds the event to its user's window, then recomputes features."""
        user_id = event["user_id"]
        user_windows[user_id].append(event)

        features = compute_features(user_id)
        features["label"] = 1 if event["is_suspicious"] else 0

        # Accumulate for offline training dataset
        self.training_data.append(features)
        return features

    def _run(self):
        """Main consumer loop — drains the event bus continuously."""
        print(f"[Consumer] Started, polling every {self.poll_interval}s")
        while self._running:
            if event_bus:
                event = event_bus.popleft()
                features = self._process_event(event)
                self.processed_count += 1

                if self.processed_count % 100 == 0:
                    print(
                        f"[Consumer] Processed {self.processed_count} events | "
                        f"Sample features for {features['user_id']}: "
                        f"tx_count_5min={features['tx_count_5min']}, "
                        f"velocity={features['velocity_ratio_5_10']}"
                    )
            else:
                time.sleep(self.poll_interval)

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from producer.event_producer import start_producer_thread

    print("Starting producer + consumer for 5 seconds...")
    start_producer_thread(events_per_second=20.0)

    consumer = StreamConsumer(poll_interval=0.05)
    consumer.start()

    time.sleep(5)
    consumer.stop()

    print(f"\nProcessed {consumer.processed_count} events")
    print(f"Training samples collected: {len(consumer.training_data)}")
    if consumer.training_data:
        sample = consumer.training_data[-1]
        print("\nSample feature vector:")
        for k, v in sample.items():
            print(f"  {k}: {v}")