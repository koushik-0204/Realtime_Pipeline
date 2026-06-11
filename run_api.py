import sys
from pathlib import Path

# Add project root to path so all modules are findable
sys.path.insert(0, str(Path(__file__).parent))

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "inference.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=["."]
    )