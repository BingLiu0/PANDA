from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = Path(os.environ.get("PANDA_DATA_ROOT", PROJECT / "workspace")).resolve()
CHECKPOINTS = Path(os.environ.get("PANDA_SFT_CHECKPOINTS", PROJECT / "checkpoints")).resolve()
sys.path[:0] = [str(PROJECT / "data_prep"), str(PROJECT / "tokenizer")]
