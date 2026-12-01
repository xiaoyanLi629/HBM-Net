"""Where the data, results and temporary caches live. Override with the environment variables below."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('HBMNET_ROOT', Path(__file__).resolve().parents[1]))     # holds data/ and results/
SCRATCH = Path(os.environ.get('HBMNET_SCRATCH', ROOT / 'scratch'))                   # fast local disk for large caches
