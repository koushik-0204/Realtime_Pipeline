import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

FEATURES = [
    "tx_count_5min", "tx_amount_sum_5min", "tx_amount_avg_5min",
    "tx_amount_max_5min", "unique_merchants_5min",
    "tx_count_10min", "tx_amount_sum_10min", "tx_amount_avg_10min",
    "tx_amount_max_10min", "unique_merchants_10min",
    "velocity_ratio_5_10",
]

DATA_DIR = Path("data")
MODEL_PATH = DATA_DIR / "fraud_model.onnx"
METADATA_PATH = DATA_DIR / "model_metadata.json"


def generate_data(n=2000):
    print("Step 1: Generating data...")
    np.random.seed(42)
    rows = []
    for _ in range(n):
        fraud = np.random.random() < 0.08
        tx5  = np.random.randint(8, 25) if fraud else np.random.randint(0, 5)
        tx10 = np.random.randint(tx5, tx5+10) if fraud else np.random.randint(max(tx5,1), tx5+8)
        amt  = np.random.uniform(5, 60) if fraud else np.random.uniform(20, 500)
        rows.append({
            "tx_count_5min":          tx5,
            "tx_amount_sum_5min":     round(amt * tx5, 2),
            "tx_amount_avg_5min":     round(amt, 2),
            "tx_amount_max_5min":     round(amt * 1.5, 2),
            "unique_merchants_5min":  1 if fraud else int(np.random.randint(1, 5)),
            "tx_count_10min":         tx10,
            "tx_amount_sum_10min":    round(amt * tx10 * 0.9, 2),
            "tx_amount_avg_10min":    round(amt * 0.95, 2),
            "tx_amount_max_10min":    round(amt * 2, 2),
            "unique_merchants_10min": 1 if fraud else int(np.random.randint(1, 6)),
            "velocity_ratio_5_10":    round(tx5/tx10 if tx10 > 0 else 0, 4),
            "label":                  int(fraud),
        })
    df = pd.DataFrame(rows)
    print(f"  {len(df)} rows | fraud rate: {df['label'].mean():.1%}")
    return df


def train(df):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    print("Step 2: Training Random Forest...")
    X = df[FEATURES].values.astype(np.float32)
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(
        n_estimators=50, max_depth=8,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    print("  Training complete")
    print(classification_report(
        y_test, clf.predict(X_test), target_names=["legit", "fraud"]
    ))
    return clf, X_train


def build_onnx_manually(clf, n_features):
    """
    Builds an ONNX graph manually using only the onnx package.
    No skl2onnx, no hummingbird, no torch needed.
    
    How it works:
      We extract every tree's split conditions from scikit-learn,
      then encode them as ONNX TreeEnsembleClassifier operator —
      a standard ONNX op that onnxruntime executes natively.
    """
    import onnx
    from onnx import helper, TensorProto, numpy_helper

    print("Step 3: Building ONNX graph manually...")

    # ── Extract tree structure from sklearn ──────────────────────────────
    nodes_featureids   = []
    nodes_modes        = []
    nodes_nodeids      = []
    nodes_treeids      = []
    nodes_truenodeids  = []
    nodes_falsenodeids = []
    nodes_values       = []
    nodes_missing_value_tracks_true = []

    leaf_classids  = []
    leaf_nodeids   = []
    leaf_treeids   = []
    leaf_values    = []

    for tree_id, estimator in enumerate(clf.estimators_):
        tree = estimator.tree_
        n_nodes = tree.node_count

        for node_id in range(n_nodes):
            nodes_treeids.append(tree_id)
            nodes_nodeids.append(node_id)

            if tree.children_left[node_id] == -1:
                # Leaf node
                nodes_modes.append("LEAF")
                nodes_featureids.append(0)
                nodes_values.append(0.0)
                nodes_truenodeids.append(0)
                nodes_falsenodeids.append(0)
                nodes_missing_value_tracks_true.append(0)

                # Class probabilities at this leaf
                value = tree.value[node_id][0]
                total = value.sum()
                for class_id in range(len(value)):
                    leaf_treeids.append(tree_id)
                    leaf_nodeids.append(node_id)
                    leaf_classids.append(class_id)
                    leaf_values.append(float(value[class_id] / total))
            else:
                # Branch node
                nodes_modes.append("BRANCH_LEQ")
                nodes_featureids.append(int(tree.feature[node_id]))
                nodes_values.append(float(tree.threshold[node_id]))
                nodes_truenodeids.append(int(tree.children_left[node_id]))
                nodes_falsenodeids.append(int(tree.children_right[node_id]))
                nodes_missing_value_tracks_true.append(0)

    # ── Build the ONNX node ──────────────────────────────────────────────
    n_classes = len(clf.classes_)

    tree_node = helper.make_node(
        "TreeEnsembleClassifier",
        inputs=["float_input"],
        outputs=["label", "probabilities"],
        domain="ai.onnx.ml",
        nodes_falsenodeids=nodes_falsenodeids,
        nodes_featureids=nodes_featureids,
        nodes_hitrates=[1.0] * len(nodes_nodeids),
        nodes_missing_value_tracks_true=nodes_missing_value_tracks_true,
        nodes_modes=nodes_modes,
        nodes_nodeids=nodes_nodeids,
        nodes_treeids=nodes_treeids,
        nodes_truenodeids=nodes_truenodeids,
        nodes_values=nodes_values,
        post_transform="NONE",
        classlabels_int64s=list(clf.classes_.astype(int)),
        class_ids=leaf_classids,
        class_nodeids=leaf_nodeids,
        class_treeids=leaf_treeids,
        class_weights=leaf_values,
    )

    # ── Graph inputs / outputs ───────────────────────────────────────────
    input_tensor = helper.make_tensor_value_info(
        "float_input", TensorProto.FLOAT, [None, n_features]
    )
    label_tensor = helper.make_tensor_value_info(
        "label", TensorProto.INT64, [None]
    )
    prob_tensor = helper.make_tensor_value_info(
        "probabilities", TensorProto.FLOAT, [None, n_classes]
    )

    graph = helper.make_graph(
        [tree_node],
        "fraud_detection",
        [input_tensor],
        [label_tensor, prob_tensor],
    )

    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("ai.onnx.ml", 3),
        ],
    )
    model.ir_version = 8

    print("  ONNX graph built successfully")
    return model


def save_onnx(model):
    import onnx
    DATA_DIR.mkdir(exist_ok=True)
    onnx.save(model, str(MODEL_PATH))
    print(f"  Saved: {MODEL_PATH}")


def verify_and_benchmark(clf):
    import onnxruntime as ort
    print("Step 4: Verifying and benchmarking...")

    sess = ort.InferenceSession(str(MODEL_PATH))
    inp  = sess.get_inputs()[0].name
    x    = np.zeros((1, len(FEATURES)), dtype=np.float32)

    out = sess.run(None, {inp: x})
    label = out[0][0]
    prob_fraud = out[1][0][1] if len(out) > 1 else 0.0
    print(f"  Test prediction: label={label}, fraud_prob={prob_fraud:.4f}")

    # Benchmark
    for _ in range(10):
        sess.run(None, {inp: x})
    t0 = time.perf_counter()
    for _ in range(500):
        sess.run(None, {inp: x})
    avg = (time.perf_counter() - t0) / 500 * 1000
    print(f"  Avg latency: {avg:.4f} ms")

    # Cross-check sklearn vs onnx on 10 samples
    X_test = np.random.rand(10, len(FEATURES)).astype(np.float32)
    sk_preds  = clf.predict(X_test)
    ort_preds = np.array([
        sess.run(None, {inp: x.reshape(1, -1)})[0][0]
        for x in X_test
    ])
    match = (sk_preds == ort_preds).all()
    print(f"  sklearn vs ONNX predictions match: {match}")


def save_metadata(df):
    print("Step 5: Saving metadata...")
    meta = {
        "feature_columns": FEATURES,
        "model_type":       "RandomForestClassifier",
        "trained_at":       time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_training_samples": len(df),
        "fraud_rate":       float(df["label"].mean()),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved: {METADATA_PATH}")
    print("\nAll done!")
    print(f"  {MODEL_PATH}")
    print(f"  {METADATA_PATH}")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df       = generate_data()
    clf, _   = train(df)
    onnx_mdl = build_onnx_manually(clf, len(FEATURES))
    save_onnx(onnx_mdl)
    verify_and_benchmark(clf)
    save_metadata(df)