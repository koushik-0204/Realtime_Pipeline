"""
Phase 1: Event Producer
-----------------------
Simulates a continuous stream of transaction events.

Conceptual note:
  Each event is one user action (card swipe, ride request, etc.)
  We push it to a shared in-memory deque so the consumer can read it
  without needing a real Kafka broker locally.

  When deploying, swap the deque with a KafkaProducer — the change is
  literally one import and one method call. All downstream code stays identical.

Why deque(maxlen=10_000)?
  If the consumer falls behind the producer, old events are dropped automatically.
  This is "backpressure" — a real Kafka cluster handles this more gracefully,
  but the behaviour is the same: slow consumers don't crash the producer.
"""

import json
import time
import random
import threading
from collections import deque
from datetime import datetime

# ---------------------------------------------------------------------------
# Shared in-memory event bus
# In production: replace with KafkaProducer / KafkaConsumer
# ---------------------------------------------------------------------------
event_bus: deque = deque(maxlen=10_000)

MERCHANT_CATEGORIES = ["grocery", "restaurant", "online", "gas", "travel", "pharmacy"]
USER_IDS = [f"user_{i:04d}" for i in range(1, 51)]   # 50 simulated users


def generate_event() -> dict:
    """
    Creates one realistic transaction event.

    The ML signal comes from AGGREGATED features computed over time windows
    (Phase 2), not from these raw fields directly.
    """
    user_id = random.choice(USER_IDS)
    # 5% chance of a suspicious user doing rapid small transactions
    is_suspicious = random.random() < 0.05

    return {
        "event_id":          f"evt_{int(time.time()*1000)}_{random.randint(1000,9999)}",
        "user_id":           user_id,
        "timestamp":         datetime.utcnow().isoformat(),
        "amount":            round(random.uniform(1.0, 50.0), 2) if is_suspicious
                             else round(random.uniform(1.0, 500.0), 2),
        "merchant_category": random.choice(MERCHANT_CATEGORIES),
        "is_suspicious":     is_suspicious,   # ground-truth label for training only
    }


def produce_events(events_per_second: float = 5.0, max_events: int = None):
    """
    Continuously pushes events onto the shared bus.

    Args:
        events_per_second: Throughput knob. Set to 100+ to stress-test latency.
        max_events:        Stop after N events (used when collecting training data).
    """
    interval = 1.0 / events_per_second
    count = 0
    print(f"[Producer] Starting — {events_per_second} events/sec")

    while True:
        event_bus.append(generate_event())
        count += 1

        if count % 50 == 0:
            print(f"[Producer] {count} events produced | bus size: {len(event_bus)}")

        if max_events and count >= max_events:
            print(f"[Producer] Done — produced {count} events")
            break

        time.sleep(interval)


def start_producer_thread(events_per_second: float = 5.0) -> threading.Thread:
    """Starts the producer in a daemon thread (auto-dies when main exits)."""
    t = threading.Thread(
        target=produce_events,
        kwargs={"events_per_second": events_per_second},
        daemon=True,
    )
    t.start()
    return t


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running producer for 3 seconds at 10 events/sec...")
    start_producer_thread(events_per_second=10.0)
    time.sleep(3)

    print(f"\nSample events in bus ({len(event_bus)} total):")
    for evt in list(event_bus)[:3]:
        print(json.dumps(evt, indent=2))