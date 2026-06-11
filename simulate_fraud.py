"""
Fraud Simulator
---------------
Injects realistic fraud scenarios into the pipeline and
hits the /predict endpoint to show detection in real time.

Three fraud patterns:
  1. Card testing  — rapid tiny transactions at one merchant
  2. Account takeover — sudden high-value burst after long silence  
  3. Velocity abuse — gradual ramp-up across merchants
"""

import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import urllib.request
from producer.event_producer import event_bus, generate_event
from consumer.stream_consumer import user_windows, compute_features
from datetime import datetime


API = "http://localhost:8000/predict"


def call_predict(user_id, features=None):
    payload = {"user_id": user_id}
    if features:
        payload["features"] = features
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        API, data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        res = urllib.request.urlopen(req, timeout=5)
        return json.loads(res.read())
    except Exception as e:
        return {"error": str(e)}


def print_result(scenario, result):
    if "error" in result:
        print(f"  ERROR: {result['error']}")
        return
    verdict = "🚨 FRAUD" if result["prediction"] == 1 else "✅ LEGIT"
    prob    = result["fraud_probability"]
    lat     = result["latency_ms"]
    src     = result.get("features_source", "?")
    print(f"  {verdict}  |  fraud_prob={prob:.4f}  |  {lat}ms  |  source={src}")


def scenario_card_testing():
    """
    Card testing: criminal runs 15+ tiny transactions rapidly
    to check if a stolen card works before making big purchase.
    Signal: high tx count, low amount, single merchant, high velocity
    """
    print("\n" + "="*55)
    print("SCENARIO 1: Card Testing Attack")
    print("="*55)
    print("Injecting 20 rapid small transactions for user_fraud_01...")

    user_id = "user_fraud_01"
    now = datetime.utcnow()

    # Inject 20 rapid small transactions into the user's window
    for i in range(20):
        event = {
            "user_id":           user_id,
            "timestamp":         now.isoformat(),
            "amount":            round(5.0 + i * 0.5, 2),
            "merchant_category": "online",
            "is_suspicious":     True,
            "event_id":          f"fraud_test_{i}",
        }
        user_windows[user_id].append(event)

    features = compute_features(user_id)
    print(f"  tx_count_5min:        {features['tx_count_5min']}")
    print(f"  tx_amount_avg_5min:   ${features['tx_amount_avg_5min']}")
    print(f"  unique_merchants_5min:{features['unique_merchants_5min']}")
    print(f"  velocity_ratio:       {features['velocity_ratio_5_10']}")
    print("Calling /predict...")
    result = call_predict(user_id)
    print_result("Card Testing", result)


def scenario_account_takeover():
    """
    Account takeover: stolen credentials used for high-value burst.
    Signal: sudden high amounts after normal history
    """
    print("\n" + "="*55)
    print("SCENARIO 2: Account Takeover")
    print("="*55)

    result = call_predict("user_takeover_01", features={
        "tx_count_5min":          12,
        "tx_amount_sum_5min":     4800.0,
        "tx_amount_avg_5min":     400.0,
        "tx_amount_max_5min":     800.0,
        "unique_merchants_5min":  1,
        "tx_count_10min":         13,
        "tx_amount_sum_10min":    4850.0,
        "tx_amount_avg_10min":    373.0,
        "tx_amount_max_10min":    800.0,
        "unique_merchants_10min": 1,
        "velocity_ratio_5_10":    0.92,
    })
    print("  High-value burst, single merchant, high velocity:")
    print_result("Account Takeover", result)


def scenario_normal_user():
    """
    Normal user making regular purchases — should be LEGIT.
    """
    print("\n" + "="*55)
    print("SCENARIO 3: Normal User (should be LEGIT)")
    print("="*55)

    result = call_predict("user_normal_01", features={
        "tx_count_5min":          1,
        "tx_amount_sum_5min":     85.0,
        "tx_amount_avg_5min":     85.0,
        "tx_amount_max_5min":     85.0,
        "unique_merchants_5min":  1,
        "tx_count_10min":         2,
        "tx_amount_sum_10min":    160.0,
        "tx_amount_avg_10min":    80.0,
        "tx_amount_max_10min":    85.0,
        "unique_merchants_10min": 2,
        "velocity_ratio_5_10":    0.50,
    })
    print("  Normal grocery + restaurant purchase:")
    print_result("Normal User", result)


def scenario_borderline():
    """
    Borderline case — slightly elevated but not clearly fraud.
    Shows the model's uncertainty at decision boundary.
    """
    print("\n" + "="*55)
    print("SCENARIO 4: Borderline Case")
    print("="*55)

    for tx_count in [3, 5, 8, 12, 16, 20]:
        result = call_predict(f"user_border_{tx_count}", features={
            "tx_count_5min":          tx_count,
            "tx_amount_sum_5min":     round(tx_count * 8.0, 2),
            "tx_amount_avg_5min":     8.0,
            "tx_amount_max_5min":     12.0,
            "unique_merchants_5min":  1,
            "tx_count_10min":         tx_count + 2,
            "tx_amount_sum_10min":    round((tx_count+2) * 8.0, 2),
            "tx_amount_avg_10min":    8.0,
            "tx_amount_max_10min":    12.0,
            "unique_merchants_10min": 1,
            "velocity_ratio_5_10":    round(tx_count/(tx_count+2), 3),
        })
        verdict = "🚨 FRAUD" if result.get("prediction") == 1 else "✅ LEGIT"
        prob    = result.get("fraud_probability", 0)
        print(f"  tx_count={tx_count:2d}  →  {verdict}  prob={prob:.4f}")


if __name__ == "__main__":
    print("Fraud Detection Simulator")
    print("Make sure the API server is running on port 8000")
    print()

    scenario_card_testing()
    scenario_account_takeover()
    scenario_normal_user()
    scenario_borderline()

    print("\n" + "="*55)
    print("Done! Check your dashboard at http://localhost:8000")
    print("="*55)