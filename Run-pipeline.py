"""
run_pipeline.py — End-to-End Pipeline Runner
---------------------------------------------
Starts all components in the correct order and runs them together:
  1. Event Producer (background thread)
  2. Stream Consumer (background thread)
  3. Feature Store writer (inside consumer)
  4. FastAPI server (foreground — blocks until Ctrl+C)

Run this after `python train.py` and `docker-compose up -d`.
"""

import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from producer.event_producer import start_producer_thread
from consumer.stream_consumer import StreamConsumer
from feature_store.store import FeatureStore
import pandas as pd


def run_consumer_with_store(consumer: StreamConsumer, store: FeatureStore):
    """Wraps the consumer to also write features to the feature store."""
    import time as _time
    from producer.event_producer import event_bus
    from consumer.stream_consumer import compute_features

    print("[Pipeline] Consumer+Store running...")
    count = 0

    while consumer._running:
        if event_bus:
            event = event_bus.popleft()
            user_id = event["user_id"]

            # Update user window
            from consumer.stream_consumer import user_windows
            user_windows[user_id].append(event)

            # Compute features
            features = compute_features(user_id)
            features["label"] = 1 if event["is_suspicious"] else 0

            # Write to both stores
            store.write_features(features)

            count += 1
            if count % 100 == 0:
                print(
                    f"[Pipeline] {count} events processed | "
                    f"last user: {user_id} | "
                    f"tx_count_5min: {features['tx_count_5min']}"
                )
        else:
            _time.sleep(0.05)


def main():
    print("=" * 60)
    print("  Real-Time Inference Pipeline")
    print("=" * 60)
    print()

    # Check model exists
    model_path = Path("data/fraud_model.onnx")
    if not model_path.exists():
        print("Model not found. Running train.py first...")
        import subprocess
        subprocess.run([sys.executable, "train.py"], check=True)

    # Start feature store
    store = FeatureStore()

    # Start event producer (10 events/sec)
    print("[Pipeline] Starting event producer...")
    start_producer_thread(events_per_second=10.0)

    # Start consumer in background
    consumer = StreamConsumer()
    consumer._running = True
    consumer_thread = threading.Thread(
        target=run_consumer_with_store,
        args=(consumer, store),
        daemon=True,
    )
    consumer_thread.start()

    print("[Pipeline] All components running!")
    print()
    print("Now start the API server in another terminal:")
    print("  uvicorn inference.api:app --reload --port 8000")
    print()
    print("Then open: http://localhost:8000")
    print()
    print("Press Ctrl+C to stop.")
    print()

    try:
        while True:
            time.sleep(5)
            from producer.event_producer import event_bus
            print(f"[Pipeline] Running | bus: {len(event_bus)} events pending")
    except KeyboardInterrupt:
        print("\n[Pipeline] Shutting down...")
        consumer._running = False
        store.close()
        print("[Pipeline] Done.")


if __name__ == "__main__":
    main()