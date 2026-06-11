"""
Phase 4: FastAPI Async Inference Engine
----------------------------------------
Serves real-time ML predictions at sub-100ms latency.

ARCHITECTURE OF ONE REQUEST:
  1. Client sends POST /predict with {user_id}
  2. API fetches feature vector from Redis (< 5ms)
  3. Feature vector is fed into ONNX Runtime (< 2ms)
  4. Prediction + probability returned as JSON

WHY async/await?
  FastAPI is built on asyncio. When your handler hits an I/O wait
  (Redis fetch, DB query), it yields control to the event loop.
  Other requests run during that pause.
  With synchronous code, 1000 concurrent requests = 1000 threads = OOM.
  With async code, 1000 concurrent requests = one thread, zero blocking.

WHY ONNX Runtime vs raw scikit-learn?
  scikit-learn.predict() calls Python code at every step.
  ONNX Runtime compiles the model to native C++ once, then runs
  it without Python overhead. ~5-10x faster for tree-based models.

SUB-100ms BREAKDOWN (rough targets):
  - Redis GET:        1-3ms
  - ONNX inference:  1-2ms
  - Serialisation:   < 1ms
  - Network:         varies (LAN ~1ms, cloud ~10ms)
  Total:             < 20ms locally, < 50ms cloud
"""

import sys
import os

# Fix import path — must happen before any local imports
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json
import time
import asyncio
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from feature_store.store import FeatureStore

# ---------------------------------------------------------------------------
# Pydantic models — input/output validation (free with FastAPI)
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    user_id: str
    # Optionally allow inline features (for users with no Redis history)
    features: Optional[dict] = None


class PredictResponse(BaseModel):
    user_id: str
    prediction: int           # 0 = legit, 1 = fraud
    fraud_probability: float
    features_source: str      # "redis" | "inline" | "default"
    latency_ms: float
    timestamp: str


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Real-Time Inference API",
    description="Sub-100ms fraud detection via ONNX + Redis feature store",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (initialised in startup event)
onnx_session = None
feature_columns = None
feature_store: FeatureStore = None

# Latency ring buffer for the dashboard
latency_history: deque = deque(maxlen=200)
prediction_history: deque = deque(maxlen=200)

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_PATH = DATA_DIR / "fraud_model.onnx"
METADATA_PATH = DATA_DIR / "model_metadata.json"


# ---------------------------------------------------------------------------
# Startup: load model once, share across all requests
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    global onnx_session, feature_columns, feature_store

    # Load feature store
    feature_store = FeatureStore()

    # Load ONNX model
    if not MODEL_PATH.exists():
        print("[API] Model not found — run train.py first")
        print("[API] Starting without model (will use mock predictions)")
        return

    try:
        import onnxruntime as ort
        # InferenceSession is thread-safe — safe to share across async handlers
        onnx_session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )
        print(f"[API] ONNX model loaded: {MODEL_PATH.name}")
    except Exception as e:
        print(f"[API] ONNX load error: {e}")

    if METADATA_PATH.exists():
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        feature_columns = meta["feature_columns"]
        print(f"[API] Feature columns loaded: {feature_columns}")


# ---------------------------------------------------------------------------
# Default features (for users with no Redis history)
# ---------------------------------------------------------------------------

DEFAULT_FEATURES = {
    "tx_count_5min": 0, "tx_amount_sum_5min": 0.0, "tx_amount_avg_5min": 0.0,
    "tx_amount_max_5min": 0.0, "unique_merchants_5min": 0,
    "tx_count_10min": 0, "tx_amount_sum_10min": 0.0, "tx_amount_avg_10min": 0.0,
    "tx_amount_max_10min": 0.0, "unique_merchants_10min": 0,
    "velocity_ratio_5_10": 0.0,
}


def run_onnx_inference(features: dict) -> tuple:
    if onnx_session is None or feature_columns is None:
        score = features.get("velocity_ratio_5_10", 0)
        prob = min(score * 1.5, 0.99)
        return (1 if prob > 0.5 else 0), prob

    x = np.array(
        [[float(features.get(col, 0.0)) for col in feature_columns]],
        dtype=np.float32,
    )

    input_name = onnx_session.get_inputs()[0].name
    outputs = onnx_session.run(None, {input_name: x})

    # outputs[0] = predicted label
    pred = int(outputs[0][0])

    # outputs[1] = probability array [p_legit, p_fraud]
    # Handle both array and other formats safely
    try:
        probs = outputs[1][0]
        if hasattr(probs, '__len__'):
            raw = float(probs[1])
            # Normalize: if value > 1.0 it's raw vote count, divide by n_estimators
            fraud_prob = raw / 50.0 if raw > 1.0 else raw
        else:
            fraud_prob = float(pred)
    except Exception:
        fraud_prob = float(pred)

    return pred, fraud_prob

# ---------------------------------------------------------------------------
# /predict endpoint
# ---------------------------------------------------------------------------

@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    t_start = time.perf_counter()

    # Step 1: get features (async Redis read)
    features_source = "default"
    if req.features:
        features = req.features
        features_source = "inline"
    else:
        # asyncio.to_thread wraps sync Redis call to avoid blocking event loop
        features = await asyncio.to_thread(
            feature_store.get_online_features, req.user_id
        )
        if features:
            features_source = "redis"
        else:
            features = {**DEFAULT_FEATURES, "user_id": req.user_id}

    # Step 2: run ONNX inference (CPU-bound, run in thread pool)
    prediction, fraud_prob = await asyncio.to_thread(run_onnx_inference, features)

    latency_ms = (time.perf_counter() - t_start) * 1000

    # Record for dashboard
    latency_history.append(latency_ms)
    prediction_history.append({
        "user_id": req.user_id,
        "prediction": prediction,
        "fraud_probability": round(fraud_prob, 4),
        "latency_ms": round(latency_ms, 2),
        "timestamp": datetime.utcnow().isoformat(),
    })

    return PredictResponse(
        user_id=req.user_id,
        prediction=prediction,
        fraud_probability=round(fraud_prob, 4),
        features_source=features_source,
        latency_ms=round(latency_ms, 2),
        timestamp=datetime.utcnow().isoformat(),
    )


# ---------------------------------------------------------------------------
# Dashboard data endpoints (consumed by dashboard.html)
# ---------------------------------------------------------------------------

@app.get("/metrics")
async def metrics():
    lats = list(latency_history)
    preds = list(prediction_history)

    if not lats:
        return {"latency": {}, "predictions": [], "total_requests": 0}

    lats_sorted = sorted(lats)
    n = len(lats_sorted)

    return {
        "latency": {
            "p50": round(lats_sorted[int(n * 0.50)], 2),
            "p95": round(lats_sorted[int(n * 0.95)], 2),
            "p99": round(lats_sorted[min(int(n * 0.99), n-1)], 2),
            "avg": round(sum(lats) / n, 2),
            "recent": [round(x, 2) for x in lats[-50:]],
        },
        "predictions": preds[-20:],
        "total_requests": len(preds),
        "fraud_count": sum(1 for p in preds if p["prediction"] == 1),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": onnx_session is not None,
        "redis_available": not feature_store._using_mock if feature_store else False,
    }


# ---------------------------------------------------------------------------
# Serve the dashboard HTML (Phase 5)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html_path = Path(__file__).parent.parent / "dashboard.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>Dashboard not found — run from project root</h1>")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "inference.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )