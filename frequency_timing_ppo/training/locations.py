"""Public code and checkpoints are separate from private data and writable run outputs."""
import os
import sys
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))
DATA_ROOT = Path(os.environ['PANDA_DATA_ROOT']).expanduser().resolve()
RUN = Path(os.environ['PANDA_RUN_DIR']).expanduser().resolve()
RUN.mkdir(parents=True, exist_ok=True)
