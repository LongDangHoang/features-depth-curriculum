import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FDC_DATA", REPO_ROOT / "data"))
REGISTRY = REPO_ROOT / "sources.yaml"
