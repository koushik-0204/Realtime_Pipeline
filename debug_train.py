import sys
print("Python:", sys.version)

try:
    import numpy as np
    print("numpy OK:", np.__version__)
except Exception as e:
    print("numpy FAILED:", e)

try:
    import sklearn
    print("sklearn OK:", sklearn.__version__)
except Exception as e:
    print("sklearn FAILED:", e)

try:
    import onnx
    print("onnx OK:", onnx.__version__)
except Exception as e:
    print("onnx FAILED:", e)

try:
    import onnxruntime as ort
    print("onnxruntime OK:", ort.__version__)
except Exception as e:
    print("onnxruntime FAILED:", e)

try:
    import skl2onnx
    print("skl2onnx OK:", skl2onnx.__version__)
except Exception as e:
    print("skl2onnx FAILED:", e)

try:
    from pathlib import Path
    Path("data").mkdir(exist_ok=True)
    Path("data/test.txt").write_text("hello")
    print("data folder write: OK")
except Exception as e:
    print("data folder write FAILED:", e)