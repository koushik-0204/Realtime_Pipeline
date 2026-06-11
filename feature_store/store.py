"""
Phase 3: Feature Store
----------------------
Manages the dual-store architecture used by all production ML platforms:

  OFFLINE STORE (CSV/Parquet)
    - Written during training data collection
    - Batch-processed, can be slow (seconds to minutes)
    - Used to train models

  ONLINE STORE (Redis)
    - Written in real-time as events arrive
    - Must be fast: sub-5ms reads
    - Used during inference to fetch the latest features for a user

KEY INSIGHT:
  Both stores hold the SAME features, just at different freshness levels
  and access patterns. The offline store is the "ground truth" history;
  the online store is the "right now" snapshot.

  Feast, Tecton, and Hopsworks are commercial feature stores that manage
  this automatically. Here we implement the core logic manually so you
  understand what they do.

Redis is used because:
  - In-memory key-value store: GET takes ~0.1ms on localhost, ~1ms on cloud
  - Supports expiry (TTL): stale features auto-delete
  - Atomic operations: no race conditions when multiple workers write
"""

import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Try to import redis; fall back to a dict-based mock for environments
# where Redis isn't running (e.g., during testing or CI)
# ---------------------------------------------------------------------------
try:
    import redis
    _REDIS_AVAILABLE = True
except ImportError:
    _REDIS_AVAILABLE = False


class MockRedis:
    """In-memory dict that mirrors the Redis API we use (get/set/exists/delete)."""
    def __init__(self):
        self._store = {}

    def set(self, key: str, value: str, ex: int = None):
        self._store[key] = value

    def get(self, key: str) -> Optional[bytes]:
        val = self._store.get(key)
        return val.encode() if isinstance(val, str) else val

    def exists(self, key: str) -> int:
        return 1 if key in self._store else 0

    def delete(self, key: str):
        self._store.pop(key, None)

    def ping(self):
        return True


DATA_DIR = Path(__file__).parent.parent / "data"
OFFLINE_CSV = DATA_DIR / "training_features.csv"


class FeatureStore:
    """
    Unified interface for reading/writing features to both stores.

    Usage:
        store = FeatureStore()
        store.write_features(features_dict)       # writes to Redis + CSV
        feats = store.get_online_features(user_id) # reads from Redis
    """

    # Redis key pattern:  "features:{user_id}"
    KEY_PREFIX = "features"
    TTL_SECONDS = 3600   # features expire after 1 hour (prevents stale data)

    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379):
        DATA_DIR.mkdir(exist_ok=True)

        # Connect to Redis (or fall back to mock)
        if _REDIS_AVAILABLE:
            try:
                self._redis = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    decode_responses=False,
                    socket_connect_timeout=1,
                )
                self._redis.ping()
                self._using_mock = False
                print("[FeatureStore] Connected to Redis")
            except Exception:
                print("[FeatureStore] Redis unavailable — using in-memory mock")
                self._redis = MockRedis()
                self._using_mock = True
        else:
            print("[FeatureStore] redis package not installed — using in-memory mock")
            self._redis = MockRedis()
            self._using_mock = True

        # CSV writer setup
        self._csv_fields = None   # lazily determined from first write
        self._csv_file = None
        self._csv_writer = None

    # ------------------------------------------------------------------
    # ONLINE STORE (Redis)
    # ------------------------------------------------------------------

    def write_online(self, features: dict):
        """
        Writes a feature vector to Redis.
        Key: "features:{user_id}"
        Value: JSON-serialised feature dict
        TTL: 1 hour (stale features auto-expire)
        """
        user_id = features.get("user_id")
        if not user_id:
            return

        key = f"{self.KEY_PREFIX}:{user_id}"
        # Store only numeric features (strings waste space in Redis)
        payload = {k: v for k, v in features.items()
                   if isinstance(v, (int, float)) or k == "user_id"}
        payload["_written_at"] = time.time()

        self._redis.set(key, json.dumps(payload), ex=self.TTL_SECONDS)

    def get_online_features(self, user_id: str) -> Optional[dict]:
        """
        Retrieves the latest feature vector for a user from Redis.
        Returns None if no features exist (new user or TTL expired).

        This is the HOT PATH — called during every inference request.
        Target: < 5ms total (including network round-trip to Redis).
        """
        key = f"{self.KEY_PREFIX}:{user_id}"
        raw = self._redis.get(key)
        if raw is None:
            return None
        return json.loads(raw)

    # ------------------------------------------------------------------
    # OFFLINE STORE (CSV)
    # ------------------------------------------------------------------

    def write_offline(self, features: dict):
        """
        Appends a feature row to the CSV training dataset.
        Called alongside write_online during stream consumption.
        """
        if self._csv_writer is None:
            self._init_csv(features)

        # Ensure all expected fields exist (fill missing with 0)
        row = {f: features.get(f, 0) for f in self._csv_fields}
        self._csv_writer.writerow(row)
        self._csv_file.flush()   # flush so data survives crashes

    def _init_csv(self, sample_features: dict):
        """Creates/opens the CSV file and writes the header row."""
        self._csv_fields = list(sample_features.keys())
        file_exists = OFFLINE_CSV.exists()

        self._csv_file = open(OFFLINE_CSV, "a", newline="")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_fields)

        if not file_exists:
            self._csv_writer.writeheader()

    def load_offline_dataset(self):
        """
        Loads the full CSV training dataset as a list of dicts.
        Called by train.py to build the model.
        """
        if not OFFLINE_CSV.exists():
            return []

        with open(OFFLINE_CSV) as f:
            return list(csv.DictReader(f))

    # ------------------------------------------------------------------
    # Unified write (call this from the consumer)
    # ------------------------------------------------------------------

    def write_features(self, features: dict):
        """Writes to both online and offline stores in one call."""
        self.write_online(features)
        self.write_offline(features)

    def close(self):
        if self._csv_file:
            self._csv_file.close()


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    store = FeatureStore()

    # Simulate writing features for a user
    sample = {
        "user_id":               "user_0001",
        "tx_count_5min":         12,
        "tx_amount_sum_5min":    85.50,
        "tx_amount_avg_5min":    7.13,
        "tx_amount_max_5min":    15.00,
        "unique_merchants_5min": 1,
        "tx_count_10min":        14,
        "tx_amount_sum_10min":   100.00,
        "tx_amount_avg_10min":   7.14,
        "tx_amount_max_10min":   15.00,
        "unique_merchants_10min": 1,
        "velocity_ratio_5_10":   0.857,
        "label":                 1,
        "computed_at":           datetime.utcnow().isoformat(),
    }

    store.write_features(sample)
    print("Written to both stores")

    # Read back from online store
    retrieved = store.get_online_features("user_0001")
    print(f"\nRetrieved from online store: {retrieved}")
    store.close()